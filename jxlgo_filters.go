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

import (
	"math"
	"math/bits"
	"sync"
	"sync/atomic"
)

// filterPlanePoolMinBits等常量定义滤波器临时浮点平面分桶对象池的容量范围与并发条带高度
const (
	filterPlanePoolMinBits = 10
	filterPlanePoolMaxBits = 24
	filterPlanePoolBuckets = filterPlanePoolMaxBits - filterPlanePoolMinBits + 1
	filterPlanePoolMaxLen  = 1 << filterPlanePoolMaxBits
	filterStripRows        = 16
)

// epfCrossCoords、epfStep0Coords与filterPlanePools保存边缘保持滤波器邻域偏移表及分桶临时平面对象池
var (
	epfCrossCoords = [5][2]int{{0, 0}, {-1, 0}, {1, 0}, {0, -1}, {0, 1}}
	epfStep0Coords = [13][2]int{
		{0, 0}, {-1, 0}, {1, 0}, {0, -1}, {0, 1},
		{1, -1}, {1, 1}, {-1, 1}, {-1, -1},
		{-2, 0}, {2, 0}, {0, 2}, {0, -2},
	}
	filterPlanePools [filterPlanePoolBuckets]sync.Pool
)

// float32Buf 包装临时浮点平面切片指针以避免sync.Pool装箱逃逸
type float32Buf struct {
	data []float32
}

// filterPlaneBucket 计算浮点平面长度对应的对象池分桶编号，超出上限返回-1
// 入参: n 浮点元素数量
// 返回: int 分桶索引（-1表示不可池化）
func filterPlaneBucket(n int) int {
	if n <= 0 || n > filterPlanePoolMaxLen {
		return -1
	}
	b := bits.Len(uint(n - 1))
	if b < filterPlanePoolMinBits {
		return 0
	}
	return b - filterPlanePoolMinBits
}

// getFilterPlaneBuf 从分桶对象池获取或分配长度为n的临时浮点平面缓冲
// 入参: n 所需浮点元素数量
// 返回: *float32Buf 可用的浮点平面缓冲指针
func getFilterPlaneBuf(n int) *float32Buf {
	if idx := filterPlaneBucket(n); idx >= 0 {
		if b, ok := filterPlanePools[idx].Get().(*float32Buf); ok {
			if cap(b.data) >= n {
				b.data = b.data[:n]
				return b
			}
			filterPlanePools[idx].Put(b)
		}
	}
	return &float32Buf{data: make([]float32, n)}
}

// putFilterPlaneBuf 按容量上限将临时浮点平面缓冲归还对应分桶对象池
// 入参: b 待归还的浮点平面缓冲指针
func putFilterPlaneBuf(b *float32Buf) {
	if b == nil {
		return
	}
	c := cap(b.data)
	if idx := filterPlaneBucket(c); idx >= 0 {
		b.data = b.data[:c]
		filterPlanePools[idx].Put(b)
	}
}

// absf32 无分支清除IEEE-754单精度浮点符号位计算绝对值
// 入参: v 单精度浮点数
// 返回: float32 绝对值结果
func absf32(v float32) float32 {
	return math.Float32frombits(math.Float32bits(v) & 0x7fffffff)
}

// runFilterRowStrips 按16行对齐水平条带并发调度滤波计算任务
// 入参: w 平面宽度, h 平面高度, workers 并发工作Goroutine数量, minPixels 启用并发的最小像素阈值, fn 处理行区间[y0,y1)的回调
func runFilterRowStrips(w, h, workers, minPixels int, fn func(y0, y1 int)) {
	if h <= 0 {
		return
	}
	if workers == 1 || w*h < minPixels || h <= filterStripRows {
		fn(0, h)
		return
	}
	numStrips := (h + filterStripRows - 1) / filterStripRows
	nw := resolveWorkers(workers, numStrips)
	if nw <= 1 {
		fn(0, h)
		return
	}
	var next atomic.Int64
	var wg sync.WaitGroup
	wg.Add(nw)
	for range nw {
		go func() {
			defer wg.Done()
			for {
				s := int(next.Add(1) - 1)
				if s >= numStrips {
					return
				}
				y0 := s * filterStripRows
				y1 := min(y0+filterStripRows, h)
				fn(y0, y1)
			}
		}()
	}
	wg.Wait()
}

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

// applyGaborish 并行对单通道或三通道平面应用3x3对称Gaborish去模糊卷积恢复滤波，通过切片引用交换消除整平面拷贝
// 入参: planes 通道浮点平面切片（长度1或3）, w 平面宽度, h 平面高度, rf 恢复滤波器配置, workers 并发工作Goroutine数量
func applyGaborish(planes [][]float32, w, h int, rf RestorationFilter, workers int) {
	if !rf.Gaborish || w <= 0 || h <= 0 {
		return
	}
	nCh := 3
	if len(planes) == 1 {
		nCh = 1
	}
	n := w * h
	var active [3]bool
	var wc, wa, wd [3]float32
	var outBufs [3]*float32Buf
	anyActive := false
	for c := range nCh {
		w1 := float64(rf.GabWeights[c][0])
		w2 := float64(rf.GabWeights[c][1])
		denom := 1.0 + 4.0*w1 + 4.0*w2
		if math.Abs(denom) < 1e-8 {
			continue
		}
		invSum := 1.0 / denom
		wc[c] = float32(invSum)
		wa[c] = float32(w1 * invSum)
		wd[c] = float32(w2 * invSum)
		active[c] = true
		outBufs[c] = getFilterPlaneBuf(n)
		anyActive = true
	}
	if !anyActive {
		return
	}
	defer func() {
		for c := range nCh {
			if outBufs[c] != nil {
				putFilterPlaneBuf(outBufs[c])
			}
		}
	}()
	runFilterRowStrips(w, h, workers, 8192, func(y0, y1 int) {
		for c := range nCh {
			if !active[c] {
				continue
			}
			src := planes[c]
			dst := outBufs[c].data
			wcc, waa, wdd := wc[c], wa[c], wd[c]
			for y := y0; y < y1; y++ {
				ym := (y - 1) * w
				if y == 0 {
					ym = 0
				}
				rowOff := y * w
				yp := (y + 1) * w
				if y+1 >= h {
					yp = (h - 1) * w
				}
				rM := src[ym : ym+w]
				r0 := src[rowOff : rowOff+w]
				rP := src[yp : yp+w]
				d0 := dst[rowOff : rowOff+w]
				if w == 1 {
					d0[0] = wcc*r0[0] + waa*(rM[0]+rP[0]+2*r0[0]) + wdd*(2*rM[0]+2*rP[0])
					continue
				}
				_ = rM[w-1]
				_ = r0[w-1]
				_ = rP[w-1]
				_ = d0[w-1]
				d0[0] = wcc*r0[0] + waa*(rM[0]+rP[0]+r0[0]+r0[1]) + wdd*(rM[0]+rM[1]+rP[0]+rP[1])
				for x := 1; x < w-1; x++ {
					adj := rM[x] + rP[x] + r0[x-1] + r0[x+1]
					diag := rM[x-1] + rM[x+1] + rP[x-1] + rP[x+1]
					d0[x] = wcc*r0[x] + waa*adj + wdd*diag
				}
				last := w - 1
				d0[last] = wcc*r0[last] + waa*(rM[last]+rP[last]+r0[last-1]+r0[last]) + wdd*(rM[last-1]+rM[last]+rP[last-1]+rP[last])
			}
		}
	})
	for c := range nCh {
		if active[c] {
			planes[c], outBufs[c].data = outBufs[c].data[:n], planes[c]
		}
	}
}

// epfPixelBorder 计算处于图像边界区域的单像素边缘保持滤波输出，使用镜像坐标处理越界邻域
// 入参: src 源通道平面切片, dst 目标通道平面切片, nCh 通道数（1或3）, w 平面宽度, h 平面高度, x 像素列坐标, y 像素行坐标, step 当前EPF步编号, coords 邻域偏移表, invSigma 归一化滤波强度倒数, s0 第一通道权重, s1 第二通道权重, s2 第三通道权重, sSum 单通道总权重
func epfPixelBorder(src [][]float32, dst [][]float32, nCh, w, h, x, y, step int, coords [][2]int, invSigma, s0, s1, s2, sSum float32) {
	idx := y*w + x
	if nCh == 1 {
		p0 := src[0]
		sumW := float32(1.0)
		sum0 := p0[idx]
		if step < 2 {
			var aIdx [5]int
			for ci, cc := range epfCrossCoords {
				aIdx[ci] = mirrorCoord(y+cc[1], h)*w + mirrorCoord(x+cc[0], w)
			}
			a0, a1, a2, a3, a4 := p0[aIdx[0]], p0[aIdx[1]], p0[aIdx[2]], p0[aIdx[3]], p0[aIdx[4]]
			for _, k := range coords[1:] {
				kx, ky := k[0], k[1]
				b0 := mirrorCoord(y+ky, h)*w + mirrorCoord(x+kx, w)
				b1 := mirrorCoord(y+ky, h)*w + mirrorCoord(x+kx-1, w)
				b2 := mirrorCoord(y+ky, h)*w + mirrorCoord(x+kx+1, w)
				b3 := mirrorCoord(y+ky-1, h)*w + mirrorCoord(x+kx, w)
				b4 := mirrorCoord(y+ky+1, h)*w + mirrorCoord(x+kx, w)
				dist := (absf32(a0-p0[b0]) + absf32(a1-p0[b1]) + absf32(a2-p0[b2]) + absf32(a3-p0[b3]) + absf32(a4-p0[b4])) * sSum
				wt := 1.0 - dist*invSigma
				if wt > 0 {
					sumW += wt
					sum0 += p0[b0] * wt
				}
			}
		} else {
			a0 := p0[idx]
			for _, k := range coords[1:] {
				pi := mirrorCoord(y+k[1], h)*w + mirrorCoord(x+k[0], w)
				dist := absf32(a0-p0[pi]) * sSum
				wt := 1.0 - dist*invSigma
				if wt > 0 {
					sumW += wt
					sum0 += p0[pi] * wt
				}
			}
		}
		dst[0][idx] = sum0 / sumW
		return
	}
	p0, p1, p2 := src[0], src[1], src[2]
	sumW := float32(1.0)
	sum0, sum1, sum2 := p0[idx], p1[idx], p2[idx]
	if step < 2 {
		var aIdx [5]int
		for ci, cc := range epfCrossCoords {
			aIdx[ci] = mirrorCoord(y+cc[1], h)*w + mirrorCoord(x+cc[0], w)
		}
		a00, a01, a02, a03, a04 := p0[aIdx[0]], p0[aIdx[1]], p0[aIdx[2]], p0[aIdx[3]], p0[aIdx[4]]
		a10, a11, a12, a13, a14 := p1[aIdx[0]], p1[aIdx[1]], p1[aIdx[2]], p1[aIdx[3]], p1[aIdx[4]]
		a20, a21, a22, a23, a24 := p2[aIdx[0]], p2[aIdx[1]], p2[aIdx[2]], p2[aIdx[3]], p2[aIdx[4]]
		for _, k := range coords[1:] {
			kx, ky := k[0], k[1]
			b0 := mirrorCoord(y+ky, h)*w + mirrorCoord(x+kx, w)
			b1 := mirrorCoord(y+ky, h)*w + mirrorCoord(x+kx-1, w)
			b2 := mirrorCoord(y+ky, h)*w + mirrorCoord(x+kx+1, w)
			b3 := mirrorCoord(y+ky-1, h)*w + mirrorCoord(x+kx, w)
			b4 := mirrorCoord(y+ky+1, h)*w + mirrorCoord(x+kx, w)
			d0 := absf32(a00-p0[b0]) + absf32(a01-p0[b1]) + absf32(a02-p0[b2]) + absf32(a03-p0[b3]) + absf32(a04-p0[b4])
			d1 := absf32(a10-p1[b0]) + absf32(a11-p1[b1]) + absf32(a12-p1[b2]) + absf32(a13-p1[b3]) + absf32(a14-p1[b4])
			d2 := absf32(a20-p2[b0]) + absf32(a21-p2[b1]) + absf32(a22-p2[b2]) + absf32(a23-p2[b3]) + absf32(a24-p2[b4])
			wt := 1.0 - (d0*s0+d1*s1+d2*s2)*invSigma
			if wt > 0 {
				sumW += wt
				sum0 += p0[b0] * wt
				sum1 += p1[b0] * wt
				sum2 += p2[b0] * wt
			}
		}
	} else {
		a0, a1, a2 := p0[idx], p1[idx], p2[idx]
		for _, k := range coords[1:] {
			pi := mirrorCoord(y+k[1], h)*w + mirrorCoord(x+k[0], w)
			dist := absf32(a0-p0[pi])*s0 + absf32(a1-p1[pi])*s1 + absf32(a2-p2[pi])*s2
			wt := 1.0 - dist*invSigma
			if wt > 0 {
				sumW += wt
				sum0 += p0[pi] * wt
				sum1 += p1[pi] * wt
				sum2 += p2[pi] * wt
			}
		}
	}
	invW := 1.0 / sumW
	dst[0][idx] = sum0 * invW
	dst[1][idx] = sum1 * invW
	dst[2][idx] = sum2 * invW
}

// epfInnerCrossRow3Ch 计算Step0或Step1安全内区单行三通道EPF，零镜像坐标并使用固定偏移与十字中心预加载
// 入参: p0 源通道0, p1 源通道1, p2 源通道2, o0 输出通道0, o1 输出通道1, o2 输出通道2, w 平面宽度, rowOff 当前行起始偏移, xStart 安全内区起始列, xEnd 安全内区结束列, yBorder 当前行是否处于8x8块边缘, offsets 相对像素偏移表, sm 步长系数, borderMul 块边界SAD倍率, s0 通道0权重, s1 通道1权重, s2 通道2权重, isVarDCT 是否为VarDCT帧, sigmaRow 当前块行起始偏移, sigmaMap 块强度图, modSigma 模块化固定强度
func epfInnerCrossRow3Ch(p0, p1, p2, o0, o1, o2 []float32, w, rowOff, xStart, xEnd int, yBorder bool, offsets []int, sm, borderMul, s0, s1, s2 float32, isVarDCT bool, sigmaRow int, sigmaMap []float32, modSigma float32) {
	for x := xStart; x < xEnd; {
		var sigma float32
		var segEnd int
		if isVarDCT {
			bx := x >> 3
			sigma = sigmaMap[sigmaRow+bx]
			segEnd = min((bx+1)<<3, xEnd)
		} else {
			sigma = modSigma
			segEnd = xEnd
		}
		if !(sigma >= 0.3) {
			copy(o0[rowOff+x:rowOff+segEnd], p0[rowOff+x:rowOff+segEnd])
			copy(o1[rowOff+x:rowOff+segEnd], p1[rowOff+x:rowOff+segEnd])
			copy(o2[rowOff+x:rowOff+segEnd], p2[rowOff+x:rowOff+segEnd])
			x = segEnd
			continue
		}
		baseInv := sm / sigma
		borderInv := baseInv * borderMul
		for ; x < segEnd; x++ {
			invSigma := baseInv
			if yBorder || (x&7) == 0 || (x&7) == 7 {
				invSigma = borderInv
			}
			idx := rowOff + x
			a0c, a0l, a0r, a0u, a0d := p0[idx], p0[idx-1], p0[idx+1], p0[idx-w], p0[idx+w]
			a1c, a1l, a1r, a1u, a1d := p1[idx], p1[idx-1], p1[idx+1], p1[idx-w], p1[idx+w]
			a2c, a2l, a2r, a2u, a2d := p2[idx], p2[idx-1], p2[idx+1], p2[idx-w], p2[idx+w]
			sumW := float32(1.0)
			sum0, sum1, sum2 := a0c, a1c, a2c
			for _, off := range offsets {
				pi := idx + off
				d0 := absf32(a0c-p0[pi]) + absf32(a0l-p0[pi-1]) + absf32(a0r-p0[pi+1]) + absf32(a0u-p0[pi-w]) + absf32(a0d-p0[pi+w])
				d1 := absf32(a1c-p1[pi]) + absf32(a1l-p1[pi-1]) + absf32(a1r-p1[pi+1]) + absf32(a1u-p1[pi-w]) + absf32(a1d-p1[pi+w])
				d2 := absf32(a2c-p2[pi]) + absf32(a2l-p2[pi-1]) + absf32(a2r-p2[pi+1]) + absf32(a2u-p2[pi-w]) + absf32(a2d-p2[pi+w])
				wt := 1.0 - (d0*s0+d1*s1+d2*s2)*invSigma
				if wt > 0 {
					sumW += wt
					sum0 += p0[pi] * wt
					sum1 += p1[pi] * wt
					sum2 += p2[pi] * wt
				}
			}
			invW := 1.0 / sumW
			o0[idx] = sum0 * invW
			o1[idx] = sum1 * invW
			o2[idx] = sum2 * invW
		}
	}
}

// epfInnerCrossRow1Ch 计算Step0或Step1安全内区单行单通道EPF
// 入参: p0 源通道0, o0 输出通道0, w 平面宽度, rowOff 当前行起始偏移, xStart 安全内区起始列, xEnd 安全内区结束列, yBorder 当前行是否处于8x8块边缘, offsets 相对像素偏移表, sm 步长系数, borderMul 块边界SAD倍率, sSum 单通道总权重, isVarDCT 是否为VarDCT帧, sigmaRow 当前块行起始偏移, sigmaMap 块强度图, modSigma 模块化固定强度
func epfInnerCrossRow1Ch(p0, o0 []float32, w, rowOff, xStart, xEnd int, yBorder bool, offsets []int, sm, borderMul, sSum float32, isVarDCT bool, sigmaRow int, sigmaMap []float32, modSigma float32) {
	for x := xStart; x < xEnd; {
		var sigma float32
		var segEnd int
		if isVarDCT {
			bx := x >> 3
			sigma = sigmaMap[sigmaRow+bx]
			segEnd = min((bx+1)<<3, xEnd)
		} else {
			sigma = modSigma
			segEnd = xEnd
		}
		if !(sigma >= 0.3) {
			copy(o0[rowOff+x:rowOff+segEnd], p0[rowOff+x:rowOff+segEnd])
			x = segEnd
			continue
		}
		baseInv := (sm / sigma) * sSum
		borderInv := baseInv * borderMul
		for ; x < segEnd; x++ {
			invSigma := baseInv
			if yBorder || (x&7) == 0 || (x&7) == 7 {
				invSigma = borderInv
			}
			idx := rowOff + x
			a0c, a0l, a0r, a0u, a0d := p0[idx], p0[idx-1], p0[idx+1], p0[idx-w], p0[idx+w]
			sumW := float32(1.0)
			sum0 := a0c
			for _, off := range offsets {
				pi := idx + off
				d0 := absf32(a0c-p0[pi]) + absf32(a0l-p0[pi-1]) + absf32(a0r-p0[pi+1]) + absf32(a0u-p0[pi-w]) + absf32(a0d-p0[pi+w])
				wt := 1.0 - d0*invSigma
				if wt > 0 {
					sumW += wt
					sum0 += p0[pi] * wt
				}
			}
			o0[idx] = sum0 / sumW
		}
	}
}

// epfInnerStep2Row3Ch 计算Step2安全内区单行三通道EPF，展开4点十字单点SAD
// 入参: p0 源通道0, p1 源通道1, p2 源通道2, o0 输出通道0, o1 输出通道1, o2 输出通道2, w 平面宽度, rowOff 当前行起始偏移, xStart 安全内区起始列, xEnd 安全内区结束列, yBorder 当前行是否处于8x8块边缘, sm 步长系数, borderMul 块边界SAD倍率, s0 通道0权重, s1 通道1权重, s2 通道2权重, isVarDCT 是否为VarDCT帧, sigmaRow 当前块行起始偏移, sigmaMap 块强度图, modSigma 模块化固定强度
func epfInnerStep2Row3Ch(p0, p1, p2, o0, o1, o2 []float32, w, rowOff, xStart, xEnd int, yBorder bool, sm, borderMul, s0, s1, s2 float32, isVarDCT bool, sigmaRow int, sigmaMap []float32, modSigma float32) {
	for x := xStart; x < xEnd; {
		var sigma float32
		var segEnd int
		if isVarDCT {
			bx := x >> 3
			sigma = sigmaMap[sigmaRow+bx]
			segEnd = min((bx+1)<<3, xEnd)
		} else {
			sigma = modSigma
			segEnd = xEnd
		}
		if !(sigma >= 0.3) {
			copy(o0[rowOff+x:rowOff+segEnd], p0[rowOff+x:rowOff+segEnd])
			copy(o1[rowOff+x:rowOff+segEnd], p1[rowOff+x:rowOff+segEnd])
			copy(o2[rowOff+x:rowOff+segEnd], p2[rowOff+x:rowOff+segEnd])
			x = segEnd
			continue
		}
		baseInv := sm / sigma
		borderInv := baseInv * borderMul
		for ; x < segEnd; x++ {
			invSigma := baseInv
			if yBorder || (x&7) == 0 || (x&7) == 7 {
				invSigma = borderInv
			}
			idx := rowOff + x
			a0, a1, a2 := p0[idx], p1[idx], p2[idx]
			sumW := float32(1.0)
			sum0, sum1, sum2 := a0, a1, a2
			pL := idx - 1
			if wt := 1.0 - (absf32(a0-p0[pL])*s0+absf32(a1-p1[pL])*s1+absf32(a2-p2[pL])*s2)*invSigma; wt > 0 {
				sumW += wt
				sum0 += p0[pL] * wt
				sum1 += p1[pL] * wt
				sum2 += p2[pL] * wt
			}
			pR := idx + 1
			if wt := 1.0 - (absf32(a0-p0[pR])*s0+absf32(a1-p1[pR])*s1+absf32(a2-p2[pR])*s2)*invSigma; wt > 0 {
				sumW += wt
				sum0 += p0[pR] * wt
				sum1 += p1[pR] * wt
				sum2 += p2[pR] * wt
			}
			pU := idx - w
			if wt := 1.0 - (absf32(a0-p0[pU])*s0+absf32(a1-p1[pU])*s1+absf32(a2-p2[pU])*s2)*invSigma; wt > 0 {
				sumW += wt
				sum0 += p0[pU] * wt
				sum1 += p1[pU] * wt
				sum2 += p2[pU] * wt
			}
			pD := idx + w
			if wt := 1.0 - (absf32(a0-p0[pD])*s0+absf32(a1-p1[pD])*s1+absf32(a2-p2[pD])*s2)*invSigma; wt > 0 {
				sumW += wt
				sum0 += p0[pD] * wt
				sum1 += p1[pD] * wt
				sum2 += p2[pD] * wt
			}
			invW := 1.0 / sumW
			o0[idx] = sum0 * invW
			o1[idx] = sum1 * invW
			o2[idx] = sum2 * invW
		}
	}
}

// epfInnerStep2Row1Ch 计算Step2安全内区单行单通道EPF
// 入参: p0 源通道0, o0 输出通道0, w 平面宽度, rowOff 当前行起始偏移, xStart 安全内区起始列, xEnd 安全内区结束列, yBorder 当前行是否处于8x8块边缘, sm 步长系数, borderMul 块边界SAD倍率, sSum 单通道总权重, isVarDCT 是否为VarDCT帧, sigmaRow 当前块行起始偏移, sigmaMap 块强度图, modSigma 模块化固定强度
func epfInnerStep2Row1Ch(p0, o0 []float32, w, rowOff, xStart, xEnd int, yBorder bool, sm, borderMul, sSum float32, isVarDCT bool, sigmaRow int, sigmaMap []float32, modSigma float32) {
	for x := xStart; x < xEnd; {
		var sigma float32
		var segEnd int
		if isVarDCT {
			bx := x >> 3
			sigma = sigmaMap[sigmaRow+bx]
			segEnd = min((bx+1)<<3, xEnd)
		} else {
			sigma = modSigma
			segEnd = xEnd
		}
		if !(sigma >= 0.3) {
			copy(o0[rowOff+x:rowOff+segEnd], p0[rowOff+x:rowOff+segEnd])
			x = segEnd
			continue
		}
		baseInv := (sm / sigma) * sSum
		borderInv := baseInv * borderMul
		for ; x < segEnd; x++ {
			invSigma := baseInv
			if yBorder || (x&7) == 0 || (x&7) == 7 {
				invSigma = borderInv
			}
			idx := rowOff + x
			a0 := p0[idx]
			sumW := float32(1.0)
			sum0 := a0
			if wt := 1.0 - absf32(a0-p0[idx-1])*invSigma; wt > 0 {
				sumW += wt
				sum0 += p0[idx-1] * wt
			}
			if wt := 1.0 - absf32(a0-p0[idx+1])*invSigma; wt > 0 {
				sumW += wt
				sum0 += p0[idx+1] * wt
			}
			if wt := 1.0 - absf32(a0-p0[idx-w])*invSigma; wt > 0 {
				sumW += wt
				sum0 += p0[idx-w] * wt
			}
			if wt := 1.0 - absf32(a0-p0[idx+w])*invSigma; wt > 0 {
				sumW += wt
				sum0 += p0[idx+w] * wt
			}
			o0[idx] = sum0 / sumW
		}
	}
}

// applyEPF 并行对单通道或三通道平面执行多步边缘保持滤波以抑制块效应与振铃伪影，通过切片引用交换与对象池消除整平面拷贝
// 入参: planes 通道浮点平面切片（长度1或3）, w 平面宽度, h 平面高度, rf 恢复滤波器配置, isVarDCT 是否为VarDCT编码帧, sigmaMap 按8x8块存储的滤波强度图, sigmaW 强度图块列数, workers 并发工作Goroutine数量
func applyEPF(planes [][]float32, w, h int, rf RestorationFilter, isVarDCT bool, sigmaMap []float32, sigmaW int, workers int) {
	if rf.EPFIters == 0 || w <= 0 || h <= 0 {
		return
	}
	modSigma := rf.EPFSigmaModular
	if !(modSigma > 0) {
		modSigma = 0
	}
	if !isVarDCT && !(modSigma >= 0.3) {
		return
	}
	nCh := 3
	if len(planes) == 1 {
		nCh = 1
	}
	fourOneMinusInvSqrt2 := 4.0 * (1.0 - math.Sqrt(0.5))
	stepSM := [3]float32{
		float32(1.65 * float64(rf.EPFPass0Scale) * fourOneMinusInvSqrt2),
		float32(1.65 * fourOneMinusInvSqrt2),
		float32(1.65 * float64(rf.EPFPass2Scale) * fourOneMinusInvSqrt2),
	}
	s0, s1, s2 := rf.EPFChannelScale[0], rf.EPFChannelScale[1], rf.EPFChannelScale[2]
	sSum := s0 + s1 + s2
	borderMul := rf.EPFBorderSADMul
	n := w * h
	var outBufs [3]*float32Buf
	var outPlanes [3][]float32
	for c := range nCh {
		outBufs[c] = getFilterPlaneBuf(n)
		outPlanes[c] = outBufs[c].data[:n]
	}
	defer func() {
		for c := range nCh {
			putFilterPlaneBuf(outBufs[c])
		}
	}()
	offsets0 := [12]int{-1, 1, -w, w, 1 - w, 1 + w, -1 + w, -1 - w, -2, 2, 2 * w, -2 * w}
	offsets1 := [4]int{-1, 1, -w, w}
	runStep := func(step int, coords [][2]int, margin int, offsets []int) {
		sm := stepSM[step]
		src := planes[:nCh]
		dst := outPlanes[:nCh]
		hasInner := w > 2*margin && h > 2*margin
		xInnerStart := margin
		xInnerEnd := w - margin
		processBorderPixel := func(x, y int, yBorder bool) {
			sigma := modSigma
			if isVarDCT {
				sigma = sigmaMap[(y>>3)*sigmaW+(x>>3)]
			}
			idx := y*w + x
			if !(sigma >= 0.3) {
				for c := range nCh {
					dst[c][idx] = src[c][idx]
				}
				return
			}
			invSigma := sm / sigma
			if yBorder || (x&7) == 0 || (x&7) == 7 {
				invSigma *= borderMul
			}
			epfPixelBorder(src, dst, nCh, w, h, x, y, step, coords, invSigma, s0, s1, s2, sSum)
		}
		runFilterRowStrips(w, h, workers, 4096, func(y0, y1 int) {
			for y := y0; y < y1; y++ {
				yBorder := (y&7) == 0 || (y&7) == 7
				if !hasInner || y < margin || y >= h-margin {
					for x := range w {
						processBorderPixel(x, y, yBorder)
					}
					continue
				}
				for x := range xInnerStart {
					processBorderPixel(x, y, yBorder)
				}
				rowOff := y * w
				sigmaRow := (y >> 3) * sigmaW
				if step < 2 {
					if nCh == 3 {
						epfInnerCrossRow3Ch(src[0], src[1], src[2], dst[0], dst[1], dst[2], w, rowOff, xInnerStart, xInnerEnd, yBorder, offsets, sm, borderMul, s0, s1, s2, isVarDCT, sigmaRow, sigmaMap, modSigma)
					} else {
						epfInnerCrossRow1Ch(src[0], dst[0], w, rowOff, xInnerStart, xInnerEnd, yBorder, offsets, sm, borderMul, sSum, isVarDCT, sigmaRow, sigmaMap, modSigma)
					}
				} else {
					if nCh == 3 {
						epfInnerStep2Row3Ch(src[0], src[1], src[2], dst[0], dst[1], dst[2], w, rowOff, xInnerStart, xInnerEnd, yBorder, sm, borderMul, s0, s1, s2, isVarDCT, sigmaRow, sigmaMap, modSigma)
					} else {
						epfInnerStep2Row1Ch(src[0], dst[0], w, rowOff, xInnerStart, xInnerEnd, yBorder, sm, borderMul, sSum, isVarDCT, sigmaRow, sigmaMap, modSigma)
					}
				}
				for x := xInnerEnd; x < w; x++ {
					processBorderPixel(x, y, yBorder)
				}
			}
		})
		for c := range nCh {
			planes[c], outBufs[c].data = outBufs[c].data[:n], planes[c]
			outPlanes[c] = outBufs[c].data[:n]
		}
	}
	if rf.EPFIters == 3 {
		runStep(0, epfStep0Coords[:], 3, offsets0[:])
	}
	runStep(1, epfCrossCoords[:], 2, offsets1[:])
	if rf.EPFIters >= 2 {
		runStep(2, epfCrossCoords[:], 1, nil)
	}
}
