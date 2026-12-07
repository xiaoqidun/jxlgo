// Copyright 2026 肖其顿 (XIAO QI DUN)
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package jxlgo

import "math"

// epfCrossCoords、epfStep0Coords保存边缘保持滤波器使用的十字形与13点菱形邻域偏移表
var (
	epfCrossCoords = [5][2]int{{0, 0}, {-1, 0}, {1, 0}, {0, -1}, {0, 1}}
	epfStep0Coords = [13][2]int{
		{0, 0}, {-1, 0}, {1, 0}, {0, -1}, {0, 1},
		{1, -1}, {1, 1}, {-1, 1}, {-1, -1},
		{-2, 0}, {2, 0}, {0, 2}, {0, -2},
	}
)

// mirrorCoord 对越界坐标按边界镜像反射映射回[0,size)有效区间
// 入参: x 原始一维坐标, size 维度长度
// 返回: int 镜像映射后的有效坐标
func mirrorCoord(x, size int) int {
	if size <= 1 {
		return 0
	}
	for x < 0 || x >= size {
		if x < 0 {
			x = -x - 1
		} else {
			x = 2*size - 1 - x
		}
	}
	return x
}

// simpleUpsampleH 使用0.25与0.75双抽头权重对浮点平面执行水平2倍上采样
// 入参: src 源通道平面, w 源平面宽度, h 平面高度, dstW 目标宽度
// 返回: []float32 水平上采样后的平面
func simpleUpsampleH(src []float32, w, h, dstW int) []float32 {
	dst := make([]float32, dstW*h)
	for y := range h {
		sRow := src[y*w : (y+1)*w]
		dRow := dst[y*dstW : (y+1)*dstW]
		for x := range w {
			a := sRow[mirrorCoord(x-1, w)]
			b := sRow[x]
			c := sRow[mirrorCoord(x+1, w)]
			dx := x * 2
			if dx < dstW {
				dRow[dx] = 0.25*a + 0.75*b
			}
			if dx+1 < dstW {
				dRow[dx+1] = 0.75*b + 0.25*c
			}
		}
	}
	return dst
}

// simpleUpsampleV 使用0.25与0.75双抽头权重对浮点平面执行垂直2倍上采样
// 入参: src 源通道平面, w 平面宽度, h 源平面高度, dstH 目标高度
// 返回: []float32 垂直上采样后的平面
func simpleUpsampleV(src []float32, w, h, dstH int) []float32 {
	dst := make([]float32, w*dstH)
	for y := range h {
		yA := mirrorCoord(y-1, h)
		yC := mirrorCoord(y+1, h)
		rA := src[yA*w : (yA+1)*w]
		rB := src[y*w : (y+1)*w]
		rC := src[yC*w : (yC+1)*w]
		dy := y * 2
		if dy < dstH {
			d0 := dst[dy*w : (dy+1)*w]
			for x := range w {
				d0[x] = 0.25*rA[x] + 0.75*rB[x]
			}
		}
		if dy+1 < dstH {
			d1 := dst[(dy+1)*w : (dy+2)*w]
			for x := range w {
				d1[x] = 0.75*rB[x] + 0.25*rC[x]
			}
		}
	}
	return dst
}

// applyJPEGUpsampling 按JPEG色度子采样配置对前三通道就地执行上采样对齐至目标尺寸
// 入参: planes 通道平面切片, ws 各通道宽度切片, hs 各通道高度切片, jpegUp 三通道JPEG上采样模式, targetW 目标宽度, targetH 目标高度
func applyJPEGUpsampling(planes [][]float32, ws, hs []int, jpegUp [3]uint8, targetW, targetH int) {
	var fhS, fvS [3]int
	maxH, maxV := 0, 0
	for c := range 3 {
		switch jpegUp[c] {
		case 1:
			fhS[c], fvS[c] = 1, 1
		case 2:
			fhS[c] = 1
		case 3:
			fvS[c] = 1
		}
		if fhS[c] > maxH {
			maxH = fhS[c]
		}
		if fvS[c] > maxV {
			maxV = fvS[c]
		}
	}
	for c := range 3 {
		needH := maxH - fhS[c]
		needV := maxV - fvS[c]
		if needH == 0 && needV == 0 {
			continue
		}
		cur := planes[c]
		cw, ch := ws[c], hs[c]
		if needH > 0 {
			cur = simpleUpsampleH(cur, cw, ch, targetW)
			cw = targetW
		}
		if needV > 0 {
			cur = simpleUpsampleV(cur, cw, ch, targetH)
			ch = targetH
		}
		planes[c] = cur
		ws[c] = cw
		hs[c] = ch
	}
}

// applyGaborish 对单通道或三通道平面就地应用3x3对称Gaborish去模糊卷积恢复滤波
// 入参: planes 通道浮点平面切片（长度1或3）, w 平面宽度, h 平面高度, rf 恢复滤波器配置
func applyGaborish(planes [][]float32, w, h int, rf RestorationFilter) {
	if !rf.Gaborish || (len(planes) != 1 && len(planes) < 3) || w <= 0 || h <= 0 {
		return
	}
	tmp := make([]float32, w*h)
	nCh := 3
	if len(planes) == 1 {
		nCh = 1
	}
	for c := range nCh {
		wcIdx := c
		if nCh == 1 {
			wcIdx = 1
		}
		w1 := float64(rf.GabWeights[wcIdx][0])
		w2 := float64(rf.GabWeights[wcIdx][1])
		denom := 1.0 + 4.0*w1 + 4.0*w2
		if math.Abs(denom) < 1e-6 {
			continue
		}
		invSum := 1.0 / denom
		wc := invSum
		wa := w1 * invSum
		wd := w2 * invSum
		src := planes[c]
		for y := range h {
			ym := mirrorCoord(y-1, h) * w
			y0 := y * w
			yp := mirrorCoord(y+1, h) * w
			for x := range w {
				xm := mirrorCoord(x-1, w)
				xp := mirrorCoord(x+1, w)
				center := float64(src[y0+x])
				adj := float64(src[ym+x]) + float64(src[yp+x]) + float64(src[y0+xm]) + float64(src[y0+xp])
				diag := float64(src[ym+xm]) + float64(src[ym+xp]) + float64(src[yp+xm]) + float64(src[yp+xp])
				tmp[y0+x] = float32(wc*center + wa*adj + wd*diag)
			}
		}
		copy(src, tmp)
	}
}

// applyEPF 对单通道或三通道平面就地执行多步边缘保持滤波以抑制块效应与振铃伪影
// 入参: planes 通道浮点平面切片（长度1或3）, w 平面宽度, h 平面高度, rf 恢复滤波器配置, isVarDCT 是否为VarDCT编码帧, sigmaMap 按8x8块存储的滤波强度图, sigmaW 强度图块列数
func applyEPF(planes [][]float32, w, h int, rf RestorationFilter, isVarDCT bool, sigmaMap []float32, sigmaW int) {
	if rf.EPFIters == 0 || (len(planes) != 1 && len(planes) < 3) || w <= 0 || h <= 0 {
		return
	}
	nCh := 3
	if len(planes) == 1 {
		nCh = 1
	}
	stepMul := [3]float64{
		1.65 * max(0.0, float64(rf.EPFPass0Scale)),
		1.65,
		1.65 * max(0.0, float64(rf.EPFPass2Scale)),
	}
	fourOneMinusInvSqrt2 := 4.0 * (1.0 - math.Sqrt(0.5))
	scale := [3]float64{
		max(0.0, float64(rf.EPFChannelScale[0])),
		max(0.0, float64(rf.EPFChannelScale[1])),
		max(0.0, float64(rf.EPFChannelScale[2])),
	}
	borderMul := max(0.0, float64(rf.EPFBorderSADMul))
	modSigma := max(0.0, float64(rf.EPFSigmaModular))
	out := make([][]float32, nCh)
	for c := range nCh {
		out[c] = make([]float32, w*h)
	}
	getSigma := func(x, y int) float64 {
		if !isVarDCT {
			return modSigma
		}
		idx := (y>>3)*sigmaW + (x >> 3)
		if idx >= len(sigmaMap) {
			return 0
		}
		return float64(sigmaMap[idx])
	}
	runStep := func(step int, coords [][2]int) {
		sm := stepMul[step] * fourOneMinusInvSqrt2
		for y := range h {
			yBorder := (y&7) == 0 || (y&7) == 7
			rowOff := y * w
			for x := range w {
				sigma := getSigma(x, y)
				if sigma < 0.3 {
					for c := range nCh {
						out[c][rowOff+x] = planes[c][rowOff+x]
					}
					continue
				}
				posMul := 1.0
				if yBorder || (x&7) == 0 || (x&7) == 7 {
					posMul = borderMul
				}
				invSigma := (sm / sigma) * posMul
				var sumW float64
				var sumC [3]float64
				for _, k := range coords {
					kx, ky := k[0], k[1]
					var dist float64
					if step < 2 {
						for _, cc := range epfCrossCoords {
							ax := mirrorCoord(x+cc[0], w)
							ay := mirrorCoord(y+cc[1], h)
							bx := mirrorCoord(x+kx+cc[0], w)
							by := mirrorCoord(y+ky+cc[1], h)
							ia := ay*w + ax
							ib := by*w + bx
							if nCh == 1 {
								dist += math.Abs(float64(planes[0][ia])-float64(planes[0][ib])) * (scale[0] + scale[1] + scale[2])
							} else {
								dist += math.Abs(float64(planes[0][ia])-float64(planes[0][ib]))*scale[0] +
									math.Abs(float64(planes[1][ia])-float64(planes[1][ib]))*scale[1] +
									math.Abs(float64(planes[2][ia])-float64(planes[2][ib]))*scale[2]
							}
						}
					} else {
						bx := mirrorCoord(x+kx, w)
						by := mirrorCoord(y+ky, h)
						ia := rowOff + x
						ib := by*w + bx
						if nCh == 1 {
							dist = math.Abs(float64(planes[0][ia])-float64(planes[0][ib])) * (scale[0] + scale[1] + scale[2])
						} else {
							dist = math.Abs(float64(planes[0][ia])-float64(planes[0][ib]))*scale[0] +
								math.Abs(float64(planes[1][ia])-float64(planes[1][ib]))*scale[1] +
								math.Abs(float64(planes[2][ia])-float64(planes[2][ib]))*scale[2]
						}
					}
					wt := 1.0 - dist*invSigma
					if wt <= 0 {
						continue
					}
					sumW += wt
					px := mirrorCoord(x+kx, w)
					py := mirrorCoord(y+ky, h)
					pi := py*w + px
					for c := range nCh {
						sumC[c] += float64(planes[c][pi]) * wt
					}
				}
				if sumW <= 0 {
					for c := range nCh {
						out[c][rowOff+x] = planes[c][rowOff+x]
					}
					continue
				}
				invW := 1.0 / sumW
				for c := range nCh {
					out[c][rowOff+x] = float32(sumC[c] * invW)
				}
			}
		}
		for c := range nCh {
			copy(planes[c], out[c])
		}
	}
	if rf.EPFIters == 3 {
		runStep(0, epfStep0Coords[:])
	}
	runStep(1, epfCrossCoords[:])
	if rf.EPFIters >= 2 {
		runStep(2, epfCrossCoords[:])
	}
}
