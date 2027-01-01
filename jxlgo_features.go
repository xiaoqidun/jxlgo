// Copyright 2026-2027 肖其顿 (XIAO QI DUN)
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
	"context"
	"math"
	"sync"
)

// splineTrig64Once、splineCos64与splineSin64保存样条64点单位圆三角查找表及懒初始化状态
var (
	splineTrig64Once sync.Once
	splineCos64      [64]float64
	splineSin64      [64]float64
)

// patchBlend 表示单个补丁通道组的混合模式、透明度通道索引与钳位标志
type patchBlend struct {
	mode         uint32
	alphaChannel uint32
	clamp        bool
}

// patchPosition 表示补丁在目标帧中的粘贴坐标及各通道混合配置
type patchPosition struct {
	x        int32
	y        int32
	blending []patchBlend
}

// patchEntry 表示来自参考帧缓冲的一个矩形补丁源区域及其全部粘贴位置
type patchEntry struct {
	ref       uint32
	x0        uint32
	y0        uint32
	width     uint32
	height    uint32
	positions []patchPosition
}

// splineEntry 表示单条样条曲线的控制点坐标及XYB颜色与宽度DCT系数
type splineEntry struct {
	points   [][2]float64
	qDctX    [32]int32
	qDctY    [32]int32
	qDctB    [32]int32
	qDctS    [32]int32
	dctX     [32]float64
	dctY     [32]float64
	dctB     [32]float64
	dctSigma [32]float64
}

// splinesData 保存帧级样条全局量化调整因子与全部样条条目
type splinesData struct {
	quantAdjust int32
	splines     []splineEntry
}

// noiseParams 保存噪声合成使用的8点强度查找表
type noiseParams struct {
	lut [8]float32
}

// refFrameBuffer 保存用于补丁、混合或LF帧引用的参考帧宽高、主色通道数、阶段标记、各通道尺寸与通道平面
type refFrameBuffer struct {
	width         int
	height        int
	numColor      int
	savedBeforeCT bool
	doYCbCr       bool
	widths        []int
	heights       []int
	planes        [][]float32
}

// patchChanPlan 保存补丁单个扩展通道在位置级预解析后的混合参数与平面索引
type patchChanPlan struct {
	mode   BlendMode
	swap   bool
	clamp  bool
	premul bool
	isA    bool
	ac     int
	ch     int
	rch    int
}

// splineSplat 表示样条重采样点评估完成后的待绘制高斯核参数与裁剪包围盒
type splineSplat struct {
	x           float64
	y           float64
	vx          float64
	vy          float64
	vb          float64
	invSigmaH   float64
	offInvSigma float64
	scale       float64
	minX        int
	maxX        int
	minY        int
	maxY        int
}

// noiseBandView 封装当前噪声行带与上下邻带缓冲，避免逐行闭包分配
type noiseBandView struct {
	cur    [3][]float32
	prev   [3][]float32
	next   [3][]float32
	w      int
	h      int
	y0     int
	nextY0 int
	full   bool
}

// upsampleExtraChannelWithHeader 按帧级ecUpsampling与通道级dimShift合并后的总倍率对扩展通道执行单级或级联非分离卷积上采样
// 入参: src 源扩展通道平面, w 源宽度, h 源高度, ecUp 帧级扩展通道上采样倍率（1、2、4或8）, dimShift 通道级下采样移位（0至7）, dstW 目标宽度, dstH 目标高度, hdr 码流头配置
// 返回: []float32 上采样后的目标尺寸浮点平面
func upsampleExtraChannelWithHeader(src []float32, w, h, ecUp, dimShift, dstW, dstH int, hdr *codestreamHeader) []float32 {
	if ecUp <= 1 && dimShift <= 0 {
		return src
	}
	if ecUp <= 0 {
		ecUp = 1
	}
	return upsamplePlaneWithHeader(src, w, h, ecUp<<dimShift, dstW, dstH, hdr)
}

// upsamplePlaneWithHeader 使用码流头中的自定义2倍、4倍、8倍核对通道平面执行单级或级联上采样
// 入参: src 源通道平面, w 源平面宽度, h 源平面高度, factor 上采样倍率（2至1024的2的幂）, dstW 目标宽度, dstH 目标高度, hdr 码流头配置
// 返回: []float32 上采样后的浮点平面
func upsamplePlaneWithHeader(src []float32, w, h, factor, dstW, dstH int, hdr *codestreamHeader) []float32 {
	switch factor {
	case 2:
		return upsampleNonSeparable(src, w, h, 2, dstW, dstH, hdr.up2Weights[:])
	case 4:
		return upsampleNonSeparable(src, w, h, 4, dstW, dstH, hdr.up4Weights[:])
	case 8:
		return upsampleNonSeparable(src, w, h, 8, dstW, dstH, hdr.up8Weights[:])
	default:
		if factor > 8 && factor <= 1024 && (factor&(factor-1)) == 0 {
			sub := factor / 8
			midW := min(w*8, (dstW+sub-1)/sub)
			midH := min(h*8, (dstH+sub-1)/sub)
			mid := upsampleNonSeparable(src, w, h, 8, midW, midH, hdr.up8Weights[:])
			return upsamplePlaneWithHeader(mid, midW, midH, sub, dstW, dstH, hdr)
		}
		return src
	}
}

// upsampleNonSeparable 使用5x5不可分离对称核及局部极值钳位对通道平面执行整数倍上采样
// 入参: src 源通道平面, w 源平面宽度, h 源平面高度, factor 上采样倍率（2、4或8）, dstW 目标宽度, dstH 目标高度, weights 对称核权重表
// 返回: []float32 上采样后的浮点平面
func upsampleNonSeparable(src []float32, w, h, factor, dstW, dstH int, weights []float32) []float32 {
	dst := make([]float32, dstW*dstH)
	if w <= 0 || h <= 0 || dstW <= 0 || dstH <= 0 {
		return dst
	}
	k := factor
	half := k / 2
	kernFlat := make([]float32, k*25*k)
	for ky := range k {
		kOff := ky * 25 * k
		for kx := range k {
			for iy := range 5 {
				var j int
				if ky < half {
					j = iy + 5*ky
				} else {
					j = (4 - iy) + 5*(k-1-ky)
				}
				for ix := range 5 {
					var i int
					if kx < half {
						i = ix + 5*kx
					} else {
						i = (4 - ix) + 5*(k-1-kx)
					}
					yMin := min(i, j)
					xMax := max(i, j)
					idx := 5*k*yMin/2 - yMin*(yMin-1)/2 + xMax - yMin
					kernFlat[kOff+(iy*5+ix)*k+kx] = weights[idx]
				}
			}
		}
	}
	sxInStart := 2
	sxInEnd := min(w-2, dstW/k)
	if sxInEnd < sxInStart {
		sxInEnd = sxInStart
	}
	leftEnd := min(w, sxInStart)
	strideBytes := int64(dstW) * 4
	evalBorder := func(rows [5][]float32, sy, sx, dstRows int) {
		var win [25]float32
		var minV, maxV float32
		if sx >= 2 && sx < w-2 {
			minV = rows[0][sx-2]
			maxV = minV
			for dy := range 5 {
				r := rows[dy][sx-2 : sx+3]
				base := dy * 5
				for dx := range 5 {
					v := r[dx]
					win[base+dx] = v
					if v < minV {
						minV = v
					}
					if v > maxV {
						maxV = v
					}
				}
			}
		} else {
			first := true
			for dy := range 5 {
				r := rows[dy]
				base := dy * 5
				for dx := range 5 {
					v := r[mirrorCoord(sx+dx-2, w)]
					win[base+dx] = v
					if first {
						minV, maxV, first = v, v, false
					} else {
						if v < minV {
							minV = v
						}
						if v > maxV {
							maxV = v
						}
					}
				}
			}
		}
		baseY := sy * k
		baseX := sx * k
		for ky := range dstRows {
			dRow := dst[(baseY+ky)*dstW:]
			kRow := kernFlat[ky*25*k:]
			for kx := range k {
				tx := baseX + kx
				if tx >= dstW {
					break
				}
				var sum float32
				for m := range 25 {
					sum += win[m] * kRow[m*k+kx]
				}
				if sum < minV {
					sum = minV
				} else if sum > maxV {
					sum = maxV
				}
				dRow[tx] = sum
			}
		}
	}
	parallelRows(dstW*k, h, func(sy0, sy1 int) {
		for sy := sy0; sy < sy1; sy++ {
			baseY := sy * k
			if baseY >= dstH {
				break
			}
			dstRows := min(k, dstH-baseY)
			var rows [5][]float32
			for dy := range 5 {
				ry := mirrorCoord(sy+dy-2, h)
				rows[dy] = src[ry*w : (ry+1)*w]
			}
			for sx := range leftEnd {
				evalBorder(rows, sy, sx, dstRows)
			}
			if sxInEnd > sxInStart {
				var a upsample5x5RowArgs
				for dy := range 5 {
					a.rows[dy] = &rows[dy][sxInStart]
				}
				a.dst = &dst[baseY*dstW+sxInStart*k]
				a.kern = &kernFlat[0]
				a.dstStride = strideBytes
				a.nSrc = int64(sxInEnd - sxInStart)
				a.factor = int64(k)
				a.dstRows = int64(dstRows)
				upsample5x5RowSIMD(&a)
			}
			for sx := sxInEnd; sx < w; sx++ {
				evalBorder(rows, sy, sx, dstRows)
			}
		}
	})
	return dst
}

// decodePatches 从位流中熵解码帧级补丁表并按帧编码填充尺寸校验补丁总数、混合信息总量与坐标合法性
// 入参: br 位流读取器, hdr 码流头配置, frameW 当前帧编码填充宽度, frameH 当前帧编码填充高度, limits 解码资源限制
// 返回: []patchEntry 解码得到的补丁条目列表, error 格式或解码错误
func decodePatches(br *bitReader, hdr *codestreamHeader, frameW, frameH int, limits Limits) ([]patchEntry, error) {
	return decodePatchesCtx(context.Background(), br, hdr, frameW, frameH, limits)
}

// decodePatchesCtx 在上下文取消与资源限制下熵解码帧级补丁表并校验补丁总数、混合信息总量与坐标合法性
// 入参: ctx 用于取消控制的上下文, br 位流读取器, hdr 码流头配置, frameW 当前帧编码填充宽度, frameH 当前帧编码填充高度, limits 解码资源限制
// 返回: []patchEntry 解码得到的补丁条目列表, error 取消、超限、格式或解码错误
func decodePatchesCtx(ctx context.Context, br *bitReader, hdr *codestreamHeader, frameW, frameH int, limits Limits) ([]patchEntry, error) {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	ed, err := newEntropyDecoderCtx(ctx, br, 10, limits, 0)
	if err != nil {
		return nil, err
	}
	defer ed.release()
	numPatches, err := ed.readUint(br, 0)
	if err != nil {
		return nil, err
	}
	pixels := uint64(max(1, frameW)) * uint64(max(1, frameH))
	maxRefPatches := uint64(1024) + pixels/4
	if maxRefPatches > 1<<24 {
		maxRefPatches = 1 << 24
	}
	maxTotalPositions := maxRefPatches * 4
	maxBlendingInfos := maxTotalPositions * 4
	if uint64(numPatches) > maxRefPatches {
		return nil, formatErr("patches", "patch reference count exceeds limit")
	}
	if err := checkLimitsMemory(limits, uint64(numPatches)*64, "patches table"); err != nil {
		return nil, err
	}
	numExtra := len(hdr.extraChannels)
	numAlpha := 0
	defaultAlpha := uint32(0)
	for i, ec := range hdr.extraChannels {
		if ec.Type == ExtraChannelAlpha {
			if numAlpha == 0 {
				defaultAlpha = uint32(i)
			}
			numAlpha++
		}
	}
	patches := make([]patchEntry, 0, min(numPatches, 1024))
	var totalPositions uint64
	var totalBlendingInfos uint64
	for i := range numPatches {
		if i&255 == 0 {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
		}
		ref, err := ed.readUint(br, 1)
		if err != nil {
			return nil, err
		}
		if ref > 3 {
			return nil, formatErr("patches", "reference frame index > 3")
		}
		x0, err := ed.readUint(br, 3)
		if err != nil {
			return nil, err
		}
		y0, err := ed.readUint(br, 3)
		if err != nil {
			return nil, err
		}
		w, err := ed.readUint(br, 2)
		if err != nil {
			return nil, err
		}
		h, err := ed.readUint(br, 2)
		if err != nil {
			return nil, err
		}
		if w == math.MaxUint32 || h == math.MaxUint32 {
			return nil, formatErr("patches", "patch dimension overflow")
		}
		cnt, err := ed.readUint(br, 7)
		if err != nil {
			return nil, err
		}
		if cnt == math.MaxUint32 {
			return nil, formatErr("patches", "patch position count overflow")
		}
		posCount := uint64(cnt) + 1
		totalPositions += posCount
		if totalPositions > maxTotalPositions {
			return nil, formatErr("patches", "patch position count exceeds limit")
		}
		if err := checkLimitsMemory(limits, totalPositions*uint64(32+(numExtra+1)*16), "patch positions"); err != nil {
			return nil, err
		}
		p := patchEntry{
			ref:       ref,
			x0:        x0,
			y0:        y0,
			width:     w + 1,
			height:    h + 1,
			positions: make([]patchPosition, 0, min(posCount, 1024)),
		}
		for j := uint64(0); j < posCount; j++ {
			if j&1023 == 0 {
				if err := ctx.Err(); err != nil {
					return nil, err
				}
			}
			var px, py int32
			if j == 0 {
				ux, err := ed.readUint(br, 4)
				if err != nil {
					return nil, err
				}
				uy, err := ed.readUint(br, 4)
				if err != nil {
					return nil, err
				}
				if ux > math.MaxInt32 || uy > math.MaxInt32 {
					return nil, formatErr("patches", "patch origin coordinate overflow")
				}
				px = int32(ux)
				py = int32(uy)
			} else {
				dx, err := ed.readUint(br, 6)
				if err != nil {
					return nil, err
				}
				dy, err := ed.readUint(br, 6)
				if err != nil {
					return nil, err
				}
				nx := int64(unpackSigned(dx)) + int64(p.positions[j-1].x)
				ny := int64(unpackSigned(dy)) + int64(p.positions[j-1].y)
				if nx < 0 || nx > math.MaxInt32 || ny < 0 || ny > math.MaxInt32 {
					return nil, formatErr("patches", "patch delta coordinate out of range")
				}
				px = int32(nx)
				py = int32(ny)
			}
			totalBlendingInfos += uint64(numExtra + 1)
			if totalBlendingInfos > maxBlendingInfos {
				return nil, formatErr("patches", "patch blending info count exceeds limit")
			}
			blends := make([]patchBlend, numExtra+1)
			for k := range numExtra + 1 {
				mode, err := ed.readUint(br, 5)
				if err != nil {
					return nil, err
				}
				if mode >= 8 {
					return nil, formatErrf("patches", "invalid patch blend mode %d", mode)
				}
				pb := patchBlend{mode: mode, alphaChannel: defaultAlpha}
				if mode > 3 && numExtra > 1 {
					ac, err := ed.readUint(br, 8)
					if err != nil {
						return nil, err
					}
					if int(ac) >= numExtra {
						return nil, formatErr("patches", "patch alpha channel out of range")
					}
					pb.alphaChannel = ac
				}
				if mode >= 3 {
					cl, err := ed.readUint(br, 9)
					if err != nil {
						return nil, err
					}
					if cl > 1 {
						return nil, formatErr("patches", "invalid patch clamp value")
					}
					pb.clamp = cl != 0
				}
				blends[k] = pb
			}
			p.positions = append(p.positions, patchPosition{x: px, y: py, blending: blends})
		}
		patches = append(patches, p)
	}
	if err := ed.finish(br); err != nil {
		return nil, err
	}
	return patches, nil
}

// clamp01 将双精度浮点数钳位至[0,1]闭区间
// 入参: v 待钳位数值
// 返回: float64 钳位后的数值
func clamp01(v float64) float64 {
	if math.IsNaN(v) || v <= 0 {
		return 0
	}
	if v >= 1 {
		return 1
	}
	return v
}

// blendSample 按指定混合模式计算背景样本与前景样本的合成结果
// 入参: mode 混合模式, oldS 背景样本值, newS 前景样本值, oldA 背景透明度, newA 前景透明度, premul 是否为预乘透明度, isAlphaChan 当前是否为对应透明度通道本身, clamp 是否钳位权重或乘数至[0,1]
// 返回: float64 混合后的样本值
func blendSample(mode BlendMode, oldS, newS, oldA, newA float64, premul, isAlphaChan, clamp bool) float64 {
	if clamp {
		if mode == BlendMul {
			newS = clamp01(newS)
		} else if mode == BlendBlend || mode == BlendMulAdd {
			newA = clamp01(newA)
		}
	}
	switch mode {
	case BlendReplace:
		return newS
	case BlendAdd:
		return oldS + newS
	case BlendMul:
		return oldS * newS
	case BlendMulAdd:
		if isAlphaChan {
			return oldA
		}
		return oldS + newA*newS
	case BlendBlend:
		alpha := oldA + newA*(1.0-oldA)
		if isAlphaChan {
			return alpha
		}
		if premul {
			return newS + oldS*(1.0-newA)
		}
		if alpha <= 0 {
			return 0
		}
		return (newA*newS + oldA*oldS*(1.0-newA)) / alpha
	default:
		return newS
	}
}

// clamp01F32 将单精度浮点数钳位至[0,1]闭区间
// 入参: v 待钳位单精度数值
// 返回: float32 钳位后的单精度数值
func clamp01F32(v float32) float32 {
	if v > 0 {
		if v < 1 {
			return v
		}
		return 1
	}
	return 0
}

// blendSampleF32 按指定混合模式执行纯单精度背景与前景样本合成
// 入参: mode 混合模式, oldS 背景样本值, newS 前景样本值, oldA 背景透明度, newA 前景透明度, premul 是否为预乘透明度, isAlphaChan 当前是否为对应透明度通道本身, clamp 是否钳位权重或乘数至[0,1]
// 返回: float32 混合后的单精度样本值
func blendSampleF32(mode BlendMode, oldS, newS, oldA, newA float32, premul, isAlphaChan, clamp bool) float32 {
	if clamp {
		if mode == BlendMul {
			newS = clamp01F32(newS)
		} else if mode == BlendBlend || mode == BlendMulAdd {
			newA = clamp01F32(newA)
		}
	}
	switch mode {
	case BlendReplace:
		return newS
	case BlendAdd:
		return oldS + newS
	case BlendMul:
		return oldS * newS
	case BlendMulAdd:
		if isAlphaChan {
			return oldA
		}
		return oldS + newA*newS
	case BlendBlend:
		alpha := oldA + newA*(1.0-oldA)
		if isAlphaChan {
			return alpha
		}
		if premul {
			return newS + oldS*(1.0-newA)
		}
		if alpha <= 0 {
			return 0
		}
		return (newA*newS + oldA*oldS*(1.0-newA)) / alpha
	default:
		return newS
	}
}

// renderPatchColorNoAlpha 按预解析模式对单个无Alpha依赖的颜色通道执行纯单精度分带并发混合
// 入参: dst 目标通道平面, src 参考帧源通道平面, w 目标帧宽度, rbW 参考帧宽度, sx0 源起始横坐标, sy0 源起始纵坐标, dx0 目标起始横坐标, dy0 目标起始纵坐标, visW 可见宽度, visH 可见高度, mode 有效混合模式, swap 是否交换前景与背景, clamp 是否钳位
func renderPatchColorNoAlpha(dst, src []float32, w, rbW, sx0, sy0, dx0, dy0, visW, visH int, mode BlendMode, swap, clamp bool) {
	if mode == BlendReplace && swap {
		return
	}
	parallelRows(visW, visH, func(ry0, ry1 int) {
		switch mode {
		case BlendReplace:
			for iy := ry0; iy < ry1; iy++ {
				sOff := (sy0+iy)*rbW + sx0
				dOff := (dy0+iy)*w + dx0
				copy(dst[dOff:dOff+visW], src[sOff:sOff+visW])
			}
		case BlendAdd:
			for iy := ry0; iy < ry1; iy++ {
				sRow := src[(sy0+iy)*rbW+sx0 : (sy0+iy)*rbW+sx0+visW]
				dRow := dst[(dy0+iy)*w+dx0 : (dy0+iy)*w+dx0+visW]
				for ix := range visW {
					dRow[ix] += sRow[ix]
				}
			}
		case BlendMul:
			if !clamp {
				for iy := ry0; iy < ry1; iy++ {
					sRow := src[(sy0+iy)*rbW+sx0 : (sy0+iy)*rbW+sx0+visW]
					dRow := dst[(dy0+iy)*w+dx0 : (dy0+iy)*w+dx0+visW]
					for ix := range visW {
						dRow[ix] *= sRow[ix]
					}
				}
			} else if !swap {
				for iy := ry0; iy < ry1; iy++ {
					sRow := src[(sy0+iy)*rbW+sx0 : (sy0+iy)*rbW+sx0+visW]
					dRow := dst[(dy0+iy)*w+dx0 : (dy0+iy)*w+dx0+visW]
					for ix := range visW {
						dRow[ix] *= clamp01F32(sRow[ix])
					}
				}
			} else {
				for iy := ry0; iy < ry1; iy++ {
					sRow := src[(sy0+iy)*rbW+sx0 : (sy0+iy)*rbW+sx0+visW]
					dRow := dst[(dy0+iy)*w+dx0 : (dy0+iy)*w+dx0+visW]
					for ix := range visW {
						dRow[ix] = clamp01F32(dRow[ix]) * sRow[ix]
					}
				}
			}
		default:
			for iy := ry0; iy < ry1; iy++ {
				sRow := src[(sy0+iy)*rbW+sx0 : (sy0+iy)*rbW+sx0+visW]
				dRow := dst[(dy0+iy)*w+dx0 : (dy0+iy)*w+dx0+visW]
				if swap {
					for ix := range visW {
						dRow[ix] = blendSampleF32(mode, sRow[ix], dRow[ix], 0, 0, false, false, clamp)
					}
				} else {
					for ix := range visW {
						dRow[ix] = blendSampleF32(mode, dRow[ix], sRow[ix], 0, 0, false, false, clamp)
					}
				}
			}
		}
	})
}

// renderPatchColorWithAlpha 对仅涉及主颜色通道与单一Alpha通道的补丁执行纯单精度分带并发混合
// 入参: planes 目标通道平面切片, rb 参考帧缓冲, numColor 主颜色通道数, refNumColor 参考帧主颜色通道数, w 目标帧宽度, sx0 源起始横坐标, sy0 源起始纵坐标, dx0 目标起始横坐标, dy0 目标起始纵坐标, visW 可见宽度, visH 可见高度, mode 有效混合模式（BlendBlend或BlendMulAdd）, swap 是否交换前景与背景, clamp 是否钳位Alpha, premul 是否预乘Alpha, ac Alpha扩展通道序号
func renderPatchColorWithAlpha(planes [][]float32, rb *refFrameBuffer, numColor, refNumColor, w, sx0, sy0, dx0, dy0, visW, visH int, mode BlendMode, swap, clamp, premul bool, ac int) {
	rbW := rb.width
	dstACh := numColor + ac
	srcACh := refNumColor + ac
	hasDstA := dstACh < len(planes)
	hasSrcA := srcACh < len(rb.planes)
	var dstAPlane, srcAPlane []float32
	if hasDstA {
		dstAPlane = planes[dstACh]
	}
	if hasSrcA {
		srcAPlane = rb.planes[srcACh]
	}
	updateAlpha := mode == BlendBlend && hasDstA
	parallelRows(visW, visH, func(ry0, ry1 int) {
		for iy := ry0; iy < ry1; iy++ {
			sOff := (sy0+iy)*rbW + sx0
			dOff := (dy0+iy)*w + dx0
			for ix := range visW {
				si := sOff + ix
				di := dOff + ix
				var oa, na float32
				if hasDstA && hasSrcA && di < len(dstAPlane) && si < len(srcAPlane) {
					oa = dstAPlane[di]
					na = srcAPlane[si]
				}
				effOA, effNA := oa, na
				if swap {
					effOA, effNA = na, oa
				}
				if clamp {
					effNA = clamp01F32(effNA)
				}
				if mode == BlendMulAdd {
					for cc := range numColor {
						srcC := cc
						if srcC >= refNumColor {
							srcC = 0
						}
						if srcC >= len(rb.planes) {
							continue
						}
						os := planes[cc][di]
						ns := rb.planes[srcC][si]
						if swap {
							planes[cc][di] = ns + effNA*os
						} else {
							planes[cc][di] = os + effNA*ns
						}
					}
					continue
				}
				oneMinusNA := 1.0 - effNA
				alpha := effOA + effNA*(1.0-effOA)
				if premul {
					for cc := range numColor {
						srcC := cc
						if srcC >= refNumColor {
							srcC = 0
						}
						if srcC >= len(rb.planes) {
							continue
						}
						os := planes[cc][di]
						ns := rb.planes[srcC][si]
						if swap {
							planes[cc][di] = os + ns*oneMinusNA
						} else {
							planes[cc][di] = ns + os*oneMinusNA
						}
					}
				} else if alpha <= 0 {
					for cc := range numColor {
						srcC := cc
						if srcC >= refNumColor {
							srcC = 0
						}
						if srcC >= len(rb.planes) {
							continue
						}
						planes[cc][di] = 0
					}
				} else {
					invAlpha := 1.0 / alpha
					wOld := effOA * oneMinusNA * invAlpha
					wNew := effNA * invAlpha
					for cc := range numColor {
						srcC := cc
						if srcC >= refNumColor {
							srcC = 0
						}
						if srcC >= len(rb.planes) {
							continue
						}
						os := planes[cc][di]
						ns := rb.planes[srcC][si]
						if swap {
							planes[cc][di] = wNew*os + wOld*ns
						} else {
							planes[cc][di] = wNew*ns + wOld*os
						}
					}
				}
				if updateAlpha && di < len(dstAPlane) {
					dstAPlane[di] = alpha
				}
			}
		}
	})
}

// renderPatchesPadded 按包含VarDCT块填充边界的尺寸校验补丁矩形并将可见区域混合渲染到当前帧平面
// 入参: planes 目标帧通道平面切片, numColor 当前阶段颜色通道数, w 目标帧有效宽度, h 目标帧有效高度, paddedW 允许校验的填充宽度, paddedH 允许校验的填充高度, patches 补丁条目列表, refs 四个参考帧缓冲槽位, hdr 码流头配置
// 返回: error 越界或缺失参考帧错误
func renderPatchesPadded(planes [][]float32, numColor, w, h, paddedW, paddedH int, patches []patchEntry, refs [4]*refFrameBuffer, hdr *codestreamHeader) error {
	numExtra := len(hdr.extraChannels)
	hasAlpha := false
	for _, ec := range hdr.extraChannels {
		if ec.Type == ExtraChannelAlpha {
			hasAlpha = true
			break
		}
	}
	var extraPlansBuf [8]patchChanPlan
	for _, p := range patches {
		rb := refs[p.ref]
		if rb == nil {
			return formatErr("patches", "referenced frame buffer is empty")
		}
		if !rb.savedBeforeCT {
			return formatErr("patches", "patch references post-color-transform frame")
		}
		pw := int64(p.width)
		ph := int64(p.height)
		sx0 := int64(p.x0)
		sy0 := int64(p.y0)
		if sx0+pw > int64(rb.width) || sy0+ph > int64(rb.height) {
			return formatErr("patches", "patch source rectangle out of bounds")
		}
		refNumColor := rb.numColor
		if refNumColor <= 0 {
			refNumColor = numColor
		}
		sx0i := int(sx0)
		sy0i := int(sy0)
		for _, pos := range p.positions {
			dx0 := int64(pos.x)
			dy0 := int64(pos.y)
			if dx0 < 0 || dy0 < 0 || dx0+pw > int64(paddedW) || dy0+ph > int64(paddedH) {
				return formatErr("patches", "patch destination rectangle out of bounds")
			}
			visH := min(int(ph), max(0, h-int(dy0)))
			visW := min(int(pw), max(0, w-int(dx0)))
			if visW <= 0 || visH <= 0 {
				continue
			}
			dx0i := int(dx0)
			dy0i := int(dy0)
			extraPlans := extraPlansBuf[:0]
			for cIdx := 1; cIdx <= numExtra; cIdx++ {
				pb := pos.blending[cIdx]
				if pb.mode == 0 {
					continue
				}
				ch := numColor + cIdx - 1
				rch := refNumColor + cIdx - 1
				if ch >= len(planes) || rch >= len(rb.planes) {
					continue
				}
				cMode, swap := patchBlendMode(pb.mode)
				ac := int(pb.alphaChannel)
				premul := false
				if cMode == BlendBlend || cMode == BlendMulAdd {
					if ac < numExtra {
						premul = hdr.extraChannels[ac].AlphaAssociated
					} else if !hasAlpha {
						if cMode == BlendBlend {
							cMode = BlendReplace
							swap = false
						} else {
							cMode = BlendAdd
							swap = false
						}
					}
				}
				isA := (cMode == BlendBlend || cMode == BlendMulAdd) && ac == cIdx-1
				extraPlans = append(extraPlans, patchChanPlan{
					mode:   cMode,
					swap:   swap,
					clamp:  pb.clamp,
					premul: premul,
					isA:    isA,
					ac:     ac,
					ch:     ch,
					rch:    rch,
				})
			}
			pb0 := pos.blending[0]
			hasColor := pb0.mode != 0
			var cMode0 BlendMode
			var swap0, premul0 bool
			ac0 := int(pb0.alphaChannel)
			if hasColor {
				cMode0, swap0 = patchBlendMode(pb0.mode)
				if !hasAlpha {
					if cMode0 == BlendBlend {
						cMode0 = BlendReplace
						swap0 = false
					} else if cMode0 == BlendMulAdd {
						cMode0 = BlendAdd
						swap0 = false
					}
				} else if (cMode0 == BlendBlend || cMode0 == BlendMulAdd) && ac0 < numExtra {
					premul0 = hdr.extraChannels[ac0].AlphaAssociated
				}
			}
			if len(extraPlans) == 0 {
				if !hasColor {
					continue
				}
				if !hasAlpha || (cMode0 != BlendBlend && cMode0 != BlendMulAdd) {
					for cc := range numColor {
						srcC := cc
						if srcC >= refNumColor {
							srcC = 0
						}
						if srcC >= len(rb.planes) {
							continue
						}
						renderPatchColorNoAlpha(planes[cc], rb.planes[srcC], w, rb.width, sx0i, sy0i, dx0i, dy0i, visW, visH, cMode0, swap0, pb0.clamp)
					}
					continue
				}
				if ac0 < numExtra {
					renderPatchColorWithAlpha(planes, rb, numColor, refNumColor, w, sx0i, sy0i, dx0i, dy0i, visW, visH, cMode0, swap0, pb0.clamp, premul0, ac0)
					continue
				}
			}
			rbW := rb.width
			needAlphaSnap := false
			for _, ep := range extraPlans {
				if ep.mode == BlendBlend || ep.mode == BlendMulAdd {
					needAlphaSnap = true
					break
				}
			}
			if !needAlphaSnap && hasColor && hasAlpha && (cMode0 == BlendBlend || cMode0 == BlendMulAdd) {
				needAlphaSnap = true
			}
			updateColorAlpha := hasColor && hasAlpha && cMode0 == BlendBlend && ac0 < numExtra && numColor+ac0 < len(planes)
			parallelRows(visW, visH, func(ry0, ry1 int) {
				var oldAStack, newAStack [16]float32
				var oldAlphas, newAlphas []float32
				if needAlphaSnap {
					if numExtra <= len(oldAStack) {
						oldAlphas = oldAStack[:numExtra]
						newAlphas = newAStack[:numExtra]
					} else {
						oldAlphas = make([]float32, numExtra)
						newAlphas = make([]float32, numExtra)
					}
				}
				for iy := ry0; iy < ry1; iy++ {
					sOff := (sy0i+iy)*rbW + sx0i
					dOff := (dy0i+iy)*w + dx0i
					for ix := range visW {
						si := sOff + ix
						di := dOff + ix
						if needAlphaSnap {
							for e := range numExtra {
								if numColor+e < len(planes) && refNumColor+e < len(rb.planes) && di < len(planes[numColor+e]) && si < len(rb.planes[refNumColor+e]) {
									oldAlphas[e] = planes[numColor+e][di]
									newAlphas[e] = rb.planes[refNumColor+e][si]
								} else {
									oldAlphas[e] = 0
									newAlphas[e] = 0
								}
							}
						}
						for _, ep := range extraPlans {
							if di >= len(planes[ep.ch]) || si >= len(rb.planes[ep.rch]) {
								continue
							}
							var oa, na float32
							if (ep.mode == BlendBlend || ep.mode == BlendMulAdd) && ep.ac < numExtra {
								oa = oldAlphas[ep.ac]
								na = newAlphas[ep.ac]
							}
							os := planes[ep.ch][di]
							ns := rb.planes[ep.rch][si]
							if ep.swap {
								planes[ep.ch][di] = blendSampleF32(ep.mode, ns, os, na, oa, ep.premul, ep.isA, ep.clamp)
							} else {
								planes[ep.ch][di] = blendSampleF32(ep.mode, os, ns, oa, na, ep.premul, ep.isA, ep.clamp)
							}
						}
						if hasColor {
							var oa, na float32
							if hasAlpha && (cMode0 == BlendBlend || cMode0 == BlendMulAdd) && ac0 < numExtra {
								oa = oldAlphas[ac0]
								na = newAlphas[ac0]
							}
							for cc := range numColor {
								srcC := cc
								if srcC >= refNumColor {
									srcC = 0
								}
								if srcC >= len(rb.planes) {
									continue
								}
								os := planes[cc][di]
								ns := rb.planes[srcC][si]
								if swap0 {
									planes[cc][di] = blendSampleF32(cMode0, ns, os, na, oa, premul0, false, pb0.clamp)
								} else {
									planes[cc][di] = blendSampleF32(cMode0, os, ns, oa, na, premul0, false, pb0.clamp)
								}
							}
							if updateColorAlpha && di < len(planes[numColor+ac0]) {
								if swap0 {
									planes[numColor+ac0][di] = blendSampleF32(BlendBlend, na, oa, na, oa, premul0, true, pb0.clamp)
								} else {
									planes[numColor+ac0][di] = blendSampleF32(BlendBlend, oa, na, oa, na, premul0, true, pb0.clamp)
								}
							}
						}
					}
				}
			})
		}
	}
	return nil
}

// decodeSplinesCtx 在上下文取消与资源限制下熵解码样条曲线控制点及量化后的颜色与宽度DCT系数
// 入参: ctx 用于取消控制的上下文, br 位流读取器, frameW 当前帧宽度, frameH 当前帧高度, limits 解码资源限制
// 返回: *splinesData 解码得到的样条数据, error 取消、超限、格式或解码错误
func decodeSplinesCtx(ctx context.Context, br *bitReader, frameW, frameH int, limits Limits) (*splinesData, error) {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	ed, err := newEntropyDecoderCtx(ctx, br, 6, limits, 0)
	if err != nil {
		return nil, err
	}
	defer ed.release()
	numSplinesVal, err := ed.readUint(br, 2)
	if err != nil {
		return nil, err
	}
	numSplines := uint64(numSplinesVal) + 1
	pixels := uint64(max(1, frameW)) * uint64(max(1, frameH))
	maxControlPoints := min(uint64(1<<20), max(uint64(1024), pixels/2))
	if numSplines > maxControlPoints {
		return nil, formatErr("splines", "spline count exceeds limit")
	}
	if err := checkLimitsMemory(limits, numSplines*1024, "splines table"); err != nil {
		return nil, err
	}
	const maxSplineCoord = int64(1 << 23)
	startX := make([]int64, 0, min(numSplines, 1024))
	startY := make([]int64, 0, min(numSplines, 1024))
	var lastX, lastY int64
	for i := uint64(0); i < numSplines; i++ {
		if i&255 == 0 {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
		}
		ux, err := ed.readUint(br, 1)
		if err != nil {
			return nil, err
		}
		uy, err := ed.readUint(br, 1)
		if err != nil {
			return nil, err
		}
		var x, y int64
		if i == 0 {
			x = int64(ux)
			y = int64(uy)
		} else {
			x = int64(unpackSigned(ux)) + lastX
			y = int64(unpackSigned(uy)) + lastY
		}
		if x <= -maxSplineCoord || x >= maxSplineCoord || y <= -maxSplineCoord || y >= maxSplineCoord {
			return nil, formatErr("splines", "spline start coordinate out of range")
		}
		startX = append(startX, x)
		startY = append(startY, y)
		lastX = x
		lastY = y
	}
	qaU, err := ed.readUint(br, 0)
	if err != nil {
		return nil, err
	}
	quantAdjust := unpackSigned(qaU)
	sd := &splinesData{
		quantAdjust: quantAdjust,
		splines:     make([]splineEntry, 0, min(numSplines, 1024)),
	}
	var totalPoints uint64
	var manhattanDist uint64
	maxManhattan := uint64(1 << 30)
	if pixels < maxManhattan/64 {
		maxManhattan = max(uint64(1<<16), pixels*64)
	}
	const maxSplineDD = int64(1 << 30)
	for i := uint64(0); i < numSplines; i++ {
		if i&255 == 0 {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
		}
		ncpVal, err := ed.readUint(br, 3)
		if err != nil {
			return nil, err
		}
		ncp := uint64(ncpVal) + 1
		totalPoints += ncp
		if totalPoints > maxControlPoints {
			return nil, formatErr("splines", "spline control point count exceeds limit")
		}
		if err := checkLimitsMemory(limits, totalPoints*256, "spline control points"); err != nil {
			return nil, err
		}
		pts := make([][2]float64, 0, min(ncp, 1024))
		pts = append(pts, [2]float64{float64(startX[i]), float64(startY[i])})
		curX, curY := startX[i], startY[i]
		var dX, dY int64
		for j := uint64(1); j < ncp; j++ {
			if j&1023 == 0 {
				if err := ctx.Err(); err != nil {
					return nil, err
				}
			}
			ux, err := ed.readUint(br, 4)
			if err != nil {
				return nil, err
			}
			uy, err := ed.readUint(br, 4)
			if err != nil {
				return nil, err
			}
			ddx := int64(unpackSigned(ux))
			ddy := int64(unpackSigned(uy))
			if ddx <= -maxSplineDD || ddx >= maxSplineDD || ddy <= -maxSplineDD || ddy >= maxSplineDD {
				return nil, formatErr("splines", "spline second derivative out of range")
			}
			dX += ddx
			dY += ddy
			if dX == 0 && dY == 0 {
				return nil, formatErr("splines", "duplicate adjacent spline control point")
			}
			if dX <= -maxSplineCoord || dX >= maxSplineCoord || dY <= -maxSplineCoord || dY >= maxSplineCoord {
				return nil, formatErr("splines", "spline step out of range")
			}
			curX += dX
			curY += dY
			if curX <= -maxSplineCoord || curX >= maxSplineCoord || curY <= -maxSplineCoord || curY >= maxSplineCoord {
				return nil, formatErr("splines", "spline control point out of range")
			}
			manhattanDist += uint64(abs64(dX)) + uint64(abs64(dY))
			if manhattanDist > maxManhattan {
				return nil, formatErr("splines", "spline total manhattan distance exceeds limit")
			}
			pts = append(pts, [2]float64{float64(curX), float64(curY)})
		}
		se := splineEntry{points: pts}
		dctDsts := [4]*[32]int32{&se.qDctX, &se.qDctY, &se.qDctB, &se.qDctS}
		for _, dst := range dctDsts {
			for k := range 32 {
				v, err := ed.readUint(br, 5)
				if err != nil {
					return nil, err
				}
				q := unpackSigned(v)
				if q == math.MinInt32 {
					return nil, formatErr("splines", "spline DCT coefficient out of range")
				}
				dst[k] = q
			}
		}
		sd.splines = append(sd.splines, se)
	}
	if err := ed.finish(br); err != nil {
		return nil, err
	}
	return sd, nil
}

// dequantizeSplines 结合通道相关性系数对样条DCT系数执行反量化
// 入参: sd 样条数据指针, baseCorrX Y到X通道基础相关系数, baseCorrB Y到B通道基础相关系数
func dequantizeSplines(sd *splinesData, baseCorrX, baseCorrB float64) {
	var qa float64
	if sd.quantAdjust >= 0 {
		qa = 1.0 + float64(sd.quantAdjust)/8.0
	} else {
		qa = 1.0 / (1.0 - float64(sd.quantAdjust)/8.0)
	}
	for i := range sd.splines {
		se := &sd.splines[i]
		for k := range 32 {
			se.dctY[k] = float64(se.qDctY[k]) * 0.075 / qa
			se.dctX[k] = float64(se.qDctX[k])*0.0042/qa + baseCorrX*se.dctY[k]
			se.dctB[k] = float64(se.qDctB[k])*0.07/qa + baseCorrB*se.dctY[k]
			se.dctSigma[k] = float64(se.qDctS[k]) * 0.3333 / qa
		}
	}
}

// initSplineTrig64 懒初始化样条32点连续IDCT使用的精确对称64点单位圆三角查找表
func initSplineTrig64() {
	splineTrig64Once.Do(func() {
		for i := range 16 {
			ang := (math.Pi / 32.0) * float64(i)
			s, c := math.Sincos(ang)
			splineCos64[i] = c
			splineSin64[i] = s
			splineCos64[16+i] = -s
			splineSin64[16+i] = c
			splineCos64[32+i] = -c
			splineSin64[32+i] = -s
			splineCos64[48+i] = s
			splineSin64[48+i] = -c
		}
	})
}

// continuousIDCT32x4 以单次小角三角调用、64点精确对称单位圆锚表与定期单位圆校正递推同时计算样条四通道32点连续IDCT值（误差低于1e-15）
// 入参: sp 样条反量化系数条目指针, t 连续插值参数, isGray 是否仅计算单通道颜色
// 返回: float64 宽度sigma, float64 X通道值, float64 Y通道值, float64 B通道值
func continuousIDCT32x4(sp *splineEntry, t float64, isGray bool) (sigma, vx, vy, vb float64) {
	initSplineTrig64()
	u := t + 0.5
	m := int(math.Round(u))
	alpha := (math.Pi / 32.0) * (u - float64(m))
	s1, c1 := math.Sincos(alpha)
	oneMinusC := (s1 * s1) / (1.0 + c1)
	ck, sk := 1.0, 0.0
	dS := &sp.dctSigma
	dX := &sp.dctX
	var acS, acX, acY, acB float64
	if isGray {
		idx := 0
		for k := 1; k < 32; k++ {
			nc := ck - (oneMinusC*ck + s1*sk)
			ns := sk + (s1*ck - oneMinusC*sk)
			if k&7 == 0 {
				inv := 1.5 - 0.5*(nc*nc+ns*ns)
				nc *= inv
				ns *= inv
			}
			ck, sk = nc, ns
			idx = (idx + m) & 63
			cosK := splineCos64[idx]*ck - splineSin64[idx]*sk
			acS += dS[k] * cosK
			acX += dX[k] * cosK
		}
		return dS[0] + math.Sqrt2*acS, dX[0] + math.Sqrt2*acX, 0, 0
	}
	dY := &sp.dctY
	dB := &sp.dctB
	idx := 0
	for k := 1; k < 32; k++ {
		nc := ck - (oneMinusC*ck + s1*sk)
		ns := sk + (s1*ck - oneMinusC*sk)
		if k&7 == 0 {
			inv := 1.5 - 0.5*(nc*nc+ns*ns)
			nc *= inv
			ns *= inv
		}
		ck, sk = nc, ns
		idx = (idx + m) & 63
		cosK := splineCos64[idx]*ck - splineSin64[idx]*sk
		acS += dS[k] * cosK
		acX += dX[k] * cosK
		acY += dY[k] * cosK
		acB += dB[k] * cosK
	}
	return dS[0] + math.Sqrt2*acS, dX[0] + math.Sqrt2*acX, dY[0] + math.Sqrt2*acY, dB[0] + math.Sqrt2*acB
}

// flushSplineSplats 按非重叠行带并发将一批样条高斯核有序叠加到目标平面
// 入参: planes 目标XYB通道平面切片, w 平面宽度, h 平面高度, isGray 是否为单通道灰度, splats 待绘制的样条核批次
func flushSplineSplats(planes [][]float32, w, h int, isGray bool, splats []splineSplat) {
	if len(splats) == 0 {
		return
	}
	p0 := planes[0]
	var p1, p2 []float32
	if !isGray {
		p1 = planes[1]
		p2 = planes[2]
	}
	parallelRows(w, h, func(y0, y1 int) {
		if isGray {
			for i := range splats {
				s := &splats[i]
				if s.maxY < y0 || s.minY >= y1 {
					continue
				}
				ys := max(s.minY, y0)
				ye := min(s.maxY, y1-1)
				for y := ys; y <= ye; y++ {
					dy := float64(y) - s.y
					dy2 := dy * dy
					rowOff := y * w
					for x := s.minX; x <= s.maxX; x++ {
						dx := float64(x) - s.x
						dInv := math.Sqrt(dx*dx+dy2) * s.invSigmaH
						f := math.Erf(dInv+s.offInvSigma) - math.Erf(dInv-s.offInvSigma)
						wgt := s.scale * f * f
						p0[rowOff+x] += float32(s.vx * wgt)
					}
				}
			}
			return
		}
		for i := range splats {
			s := &splats[i]
			if s.maxY < y0 || s.minY >= y1 {
				continue
			}
			ys := max(s.minY, y0)
			ye := min(s.maxY, y1-1)
			for y := ys; y <= ye; y++ {
				dy := float64(y) - s.y
				dy2 := dy * dy
				rowOff := y * w
				for x := s.minX; x <= s.maxX; x++ {
					dx := float64(x) - s.x
					dInv := math.Sqrt(dx*dx+dy2) * s.invSigmaH
					f := math.Erf(dInv+s.offInvSigma) - math.Erf(dInv-s.offInvSigma)
					wgt := s.scale * f * f
					idx := rowOff + x
					p0[idx] += float32(s.vx * wgt)
					p1[idx] += float32(s.vy * wgt)
					p2[idx] += float32(s.vb * wgt)
				}
			}
		}
	})
}

// renderSplines 通过向心Catmull-Rom细分、弧长重采样与高斯误差函数核将样条叠加渲染到XYB平面
// 入参: planes 目标XYB通道平面切片, w 平面宽度, h 平面高度, sd 反量化后的样条数据
// 返回: error 渲染面积超出安全上限时返回错误
func renderSplines(planes [][]float32, w, h int, sd *splinesData) error {
	type arcSample struct {
		x   float64
		y   float64
		len float64
	}
	const splineFlushBatch = 8192
	sqrtOneEighth := math.Sqrt(0.125)
	areaBudget := max(int64(w)*int64(h)*1024, int64(1<<26))
	var areaUsed int64
	isGray := len(planes) == 1
	maxSamples := min(1<<22, max(w+h, 1024)*256)
	var ext [][2]float64
	var upsampled [][2]float64
	var samples []arcSample
	var splats []splineSplat
	for si := range sd.splines {
		sp := &sd.splines[si]
		pts := sp.points
		if len(pts) < 2 {
			continue
		}
		ext = ext[:0]
		if cap(ext) < len(pts)+2 {
			ext = make([][2]float64, 0, len(pts)+2)
		}
		ext = append(ext, [2]float64{2*pts[0][0] - pts[1][0], 2*pts[0][1] - pts[1][1]})
		ext = append(ext, pts...)
		n := len(pts)
		ext = append(ext, [2]float64{2*pts[n-1][0] - pts[n-2][0], 2*pts[n-1][1] - pts[n-2][1]})
		needUp := (len(ext)-3)*16 + 1
		upsampled = upsampled[:0]
		if cap(upsampled) < needUp {
			upsampled = make([][2]float64, 0, needUp)
		}
		for i := 0; i < len(ext)-3; i++ {
			p := ext[i : i+4]
			upsampled = append(upsampled, p[1])
			var t [4]float64
			for k := 1; k < 4; k++ {
				dx := p[k][0] - p[k-1][0]
				dy := p[k][1] - p[k-1][1]
				t[k] = t[k-1] + math.Sqrt(math.Sqrt(dx*dx+dy*dy))
			}
			for step := 1; step < 16; step++ {
				knot := t[1] + (float64(step)*(1.0/16.0))*(t[2]-t[1])
				var a [3][2]float64
				for k := range 3 {
					denom := t[k+1] - t[k]
					var f float64
					if denom > 0 {
						f = (knot - t[k]) / denom
					}
					a[k][0] = p[k][0] + f*(p[k+1][0]-p[k][0])
					a[k][1] = p[k][1] + f*(p[k+1][1]-p[k][1])
				}
				var b [2][2]float64
				for k := range 2 {
					denom := t[k+2] - t[k]
					var f float64
					if denom > 0 {
						f = (knot - t[k]) / denom
					}
					b[k][0] = a[k][0] + f*(a[k+1][0]-a[k][0])
					b[k][1] = a[k][1] + f*(a[k+1][1]-a[k][1])
				}
				denom := t[2] - t[1]
				var f float64
				if denom > 0 {
					f = (knot - t[1]) / denom
				}
				upsampled = append(upsampled, [2]float64{
					b[0][0] + f*(b[1][0]-b[0][0]),
					b[0][1] + f*(b[1][1]-b[0][1]),
				})
			}
		}
		upsampled = append(upsampled, pts[len(pts)-1])
		samples = samples[:0]
		cur := upsampled[0]
		next := 0
		samples = append(samples, arcSample{x: cur[0], y: cur[1], len: 1.0})
		for next < len(upsampled) && len(samples) < maxSamples {
			prev := cur
			arc := 0.0
			for {
				if next == len(upsampled) {
					samples = append(samples, arcSample{x: prev[0], y: prev[1], len: arc})
					break
				}
				dx := upsampled[next][0] - prev[0]
				dy := upsampled[next][1] - prev[1]
				dist := math.Hypot(dx, dy)
				if math.IsNaN(dist) || math.IsInf(dist, 0) {
					next = len(upsampled)
					break
				}
				if arc+dist >= 1.0 && dist > 0 {
					f := (1.0 - arc) / dist
					cur = [2]float64{prev[0] + f*dx, prev[1] + f*dy}
					samples = append(samples, arcSample{x: cur[0], y: cur[1], len: 1.0})
					break
				}
				arc += dist
				prev = upsampled[next]
				next++
			}
		}
		totalArc := float64(len(samples) - 1)
		if next >= len(upsampled) && len(samples) >= 2 {
			totalArc = float64(len(samples)-2) + samples[len(samples)-1].len
		}
		if !(totalArc > 0) {
			continue
		}
		invTotalArc := 1.0 / totalArc
		for i, smp := range samples {
			if math.IsNaN(smp.x) || math.IsNaN(smp.y) || math.IsInf(smp.x, 0) || math.IsInf(smp.y, 0) {
				continue
			}
			afs := min(1.0, float64(i)*invTotalArc)
			sigma, vx, vy, vb := continuousIDCT32x4(sp, 31.0*afs, isGray)
			absSigma := math.Abs(sigma)
			if absSigma < 1e-6 || math.IsNaN(absSigma) || math.IsInf(absSigma, 0) {
				continue
			}
			maxMag := math.Abs(vx)
			if !isGray {
				maxMag = max(maxMag, max(math.Abs(vy), math.Abs(vb)))
			}
			if maxMag*smp.len*absSigma < 1e-7 {
				continue
			}
			radius := math.Ceil(4.0*absSigma + 2.0)
			if prod := maxMag * smp.len * absSigma; prod > 1e-4 {
				if r2 := math.Ceil(math.Sqrt(2.0*absSigma*absSigma*math.Log(prod/1e-4))) + 2.0; r2 > radius {
					radius = r2
				}
			}
			if smp.x+radius < 0 || smp.x-radius >= float64(w) || smp.y+radius < 0 || smp.y-radius >= float64(h) {
				continue
			}
			minX := int(math.Max(0, math.Min(float64(w-1), math.Floor(smp.x-radius))))
			maxX := int(math.Max(0, math.Min(float64(w-1), math.Ceil(smp.x+radius))))
			minY := int(math.Max(0, math.Min(float64(h-1), math.Floor(smp.y-radius))))
			maxY := int(math.Max(0, math.Min(float64(h-1), math.Ceil(smp.y+radius))))
			areaUsed += int64(maxX-minX+1) * int64(maxY-minY+1)
			if areaUsed > areaBudget {
				return formatErr("splines", "spline rendered area exceeds limit")
			}
			invSigma := 1.0 / sigma
			splats = append(splats, splineSplat{
				x:           smp.x,
				y:           smp.y,
				vx:          vx,
				vy:          vy,
				vb:          vb,
				invSigmaH:   0.5 * invSigma,
				offInvSigma: sqrtOneEighth * invSigma,
				scale:       smp.len * sigma * 0.25,
				minX:        minX,
				maxX:        maxX,
				minY:        minY,
				maxY:        maxY,
			})
			if len(splats) >= splineFlushBatch {
				flushSplineSplats(planes, w, h, isGray, splats)
				splats = splats[:0]
			}
		}
	}
	flushSplineSplats(planes, w, h, isGray, splats)
	return nil
}

// decodeNoiseParams 从位流读取8个10位定点数并解码为噪声强度查找表
// 入参: br 位流读取器
// 返回: noiseParams 解码得到的噪声参数, error 位流读取错误
func decodeNoiseParams(br *bitReader) (noiseParams, error) {
	var np noiseParams
	for i := range 8 {
		v, err := br.readBits(10)
		if err != nil {
			return np, err
		}
		np.lut[i] = float32(v) / 1024.0
	}
	return np, nil
}

// encodeNoiseParams 将噪声强度查找表量化为8个10位整数并写入位流
// 入参: bw 位流写入器, np 噪声参数
func encodeNoiseParams(bw *bitWriter, np noiseParams) {
	for i := range 8 {
		v := int(math.Round(float64(np.lut[i]) * 1024.0))
		if v < 0 {
			v = 0
		} else if v > 1023 {
			v = 1023
		}
		bw.writeBits(uint64(v), 10)
	}
}

// noiseLUTFromISO 按libjxl全画幅35mm物理光子散粒噪声模型生成8点噪声强度查找表
// 入参: iso 等效ISO感光度值, w 图像宽度, h 图像高度
// 返回: [8]float32 噪声强度查找表
func noiseLUTFromISO(iso float32, w, h int) [8]float32 {
	var lut [8]float32
	if iso <= 0 || math.IsNaN(float64(iso)) || math.IsInf(float64(iso), 0) {
		return lut
	}
	if w <= 0 || h <= 0 {
		w, h = 1920, 1080
	}
	const (
		sensorLongUm  = 36000.0
		sensorShortUm = 24000.0
		photonsPerUm2 = 21000.0
		readNoise     = 1.0
		opsBias       = 0.0037930732552754493
		lapDivGain    = 0.22 * 2.0 * 1.131370849898476
	)
	longDim := float64(max(w, h))
	shortDim := float64(min(w, h))
	pitchUm := min(sensorLongUm/longDim, sensorShortUm/shortDim)
	pixelArea := pitchUm * pitchUm
	photonsPerFullWell := max(1.0, pixelArea*photonsPerUm2/float64(iso))
	cbBias := math.Cbrt(opsBias)
	for i := range 8 {
		y := float64(i) / 3.0
		v := y + cbBias
		yLin := max(0.0, v*v*v-opsBias)
		varPhotons := yLin*photonsPerFullWell + readNoise*readNoise
		sigmaLin := math.Sqrt(varPhotons) / photonsPerFullWell
		dXYB := 1.0 / (3.0 * v * v)
		sigma := (sigmaLin * dXYB) / lapDivGain
		if sigma > 0.999 {
			sigma = 0.999
		}
		lut[i] = float32(sigma)
	}
	return lut
}

// encodeSplines 将公开样条列表差分编码、量化并熵编码写入位流
// 入参: bw 位流写入器, splines 样条列表, baseCorrX Y到X通道基础相关系数, baseCorrB Y到B通道基础相关系数
// 返回: error 样条参数无效或编码错误
func encodeSplines(bw *bitWriter, splines []Spline, baseCorrX, baseCorrB float64) error {
	if len(splines) == 0 {
		return nil
	}
	qa := splines[0].QuantDelta
	if qa < -10000 || qa > 10000 {
		return formatErr("splines", "quantization adjustment out of range")
	}
	for i := 1; i < len(splines); i++ {
		if splines[i].QuantDelta != qa {
			return formatErr("splines", "inconsistent QuantDelta across splines")
		}
	}
	ordered := splines
	if len(splines[0].Points) > 0 && (math.Round(splines[0].Points[0][0]) < 0 || math.Round(splines[0].Points[0][1]) < 0) {
		nonNegIdx := -1
		for i := 1; i < len(splines); i++ {
			if len(splines[i].Points) > 0 && math.Round(splines[i].Points[0][0]) >= 0 && math.Round(splines[i].Points[0][1]) >= 0 {
				nonNegIdx = i
				break
			}
		}
		if nonNegIdx < 0 {
			return formatErr("splines", "at least one spline must have a non-negative start point")
		}
		ordered = make([]Spline, len(splines))
		copy(ordered, splines)
		ordered[0], ordered[nonNegIdx] = ordered[nonNegIdx], ordered[0]
	}
	splines = ordered
	var qaScale float64
	if qa >= 0 {
		qaScale = 1.0 + float64(qa)/8.0
	} else {
		qaScale = 1.0 / (1.0 - float64(qa)/8.0)
	}
	var tokens []entropyToken
	tokens = append(tokens, entropyToken{ctx: 2, val: uint32(len(splines) - 1)})
	startXs := make([]int64, len(splines))
	startYs := make([]int64, len(splines))
	var lastX, lastY int64
	const splineCoordLimit = int64(1<<23) - 1
	checkCoord := func(v float64) (int64, error) {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return 0, formatErr("splines", "spline coordinate is not finite")
		}
		iv := int64(math.Round(v))
		if iv < -splineCoordLimit || iv > splineCoordLimit {
			return 0, formatErr("splines", "spline coordinate out of range")
		}
		return iv, nil
	}
	for i, sp := range splines {
		if len(sp.Points) == 0 {
			return formatErr("splines", "spline must have at least 1 control point")
		}
		sx, err := checkCoord(sp.Points[0][0])
		if err != nil {
			return err
		}
		sy, err := checkCoord(sp.Points[0][1])
		if err != nil {
			return err
		}
		if i == 0 {
			tokens = append(tokens, entropyToken{ctx: 1, val: uint32(sx)}, entropyToken{ctx: 1, val: uint32(sy)})
		} else {
			tokens = append(tokens, entropyToken{ctx: 1, val: packSigned(int32(sx - lastX))}, entropyToken{ctx: 1, val: packSigned(int32(sy - lastY))})
		}
		startXs[i], startYs[i] = sx, sy
		lastX, lastY = sx, sy
	}
	tokens = append(tokens, entropyToken{ctx: 0, val: packSigned(qa)})
	for i, sp := range splines {
		pts := sp.Points
		tokens = append(tokens, entropyToken{ctx: 3, val: uint32(len(pts) - 1)})
		curX := startXs[i]
		curY := startYs[i]
		var prevDX, prevDY int64
		for j := 1; j < len(pts); j++ {
			nx, err := checkCoord(pts[j][0])
			if err != nil {
				return err
			}
			ny, err := checkCoord(pts[j][1])
			if err != nil {
				return err
			}
			dx := nx - curX
			dy := ny - curY
			if dx == 0 && dy == 0 {
				return formatErr("splines", "duplicate adjacent spline control point")
			}
			if dx <= -(1<<23) || dx >= (1<<23) || dy <= -(1<<23) || dy >= (1<<23) {
				return formatErr("splines", "spline control point delta out of range")
			}
			ddx := dx - prevDX
			ddy := dy - prevDY
			tokens = append(tokens, entropyToken{ctx: 4, val: packSigned(int32(ddx))}, entropyToken{ctx: 4, val: packSigned(int32(ddy))})
			prevDX, prevDY = dx, dy
			curX, curY = nx, ny
		}
		clampSplineCoeff := func(v float64) int32 {
			q := roundClampInt32(v)
			if q == math.MinInt32 {
				return -math.MaxInt32
			}
			return q
		}
		var qY [32]int32
		for k := range 32 {
			if math.IsNaN(sp.ColorY[k]) || math.IsInf(sp.ColorY[k], 0) ||
				math.IsNaN(sp.ColorX[k]) || math.IsInf(sp.ColorX[k], 0) ||
				math.IsNaN(sp.ColorB[k]) || math.IsInf(sp.ColorB[k], 0) ||
				math.IsNaN(sp.Sigma[k]) || math.IsInf(sp.Sigma[k], 0) {
				return formatErr("splines", "spline coefficient is not finite")
			}
			qY[k] = clampSplineCoeff(sp.ColorY[k] * qaScale / 0.075)
		}
		for k := range 32 {
			recY := float64(qY[k]) * 0.075 / qaScale
			qX := clampSplineCoeff((sp.ColorX[k] - baseCorrX*recY) * qaScale / 0.0042)
			tokens = append(tokens, entropyToken{ctx: 5, val: packSigned(qX)})
		}
		for k := range 32 {
			tokens = append(tokens, entropyToken{ctx: 5, val: packSigned(qY[k])})
		}
		for k := range 32 {
			recY := float64(qY[k]) * 0.075 / qaScale
			qB := clampSplineCoeff((sp.ColorB[k] - baseCorrB*recY) * qaScale / 0.07)
			tokens = append(tokens, entropyToken{ctx: 5, val: packSigned(qB)})
		}
		for k := range 32 {
			qS := clampSplineCoeff(sp.Sigma[k] * qaScale / 0.3333)
			tokens = append(tokens, entropyToken{ctx: 5, val: packSigned(qS)})
		}
	}
	encodeEntropyStreamPrefix(bw, 6, tokens, []uint8{0, 1, 2, 3, 4, 5}, nil)
	return nil
}

// encodePatches 将补丁条目列表差分并前缀熵编码写入位流
// 入参: bw 位流写入器, patches 补丁条目列表, hdr 码流头配置
// 返回: error 补丁参数无效或编码错误
func encodePatches(bw *bitWriter, patches []patchEntry, hdr *codestreamHeader) error {
	numExtra := len(hdr.extraChannels)
	var tokens []entropyToken
	tokens = append(tokens, entropyToken{ctx: 0, val: uint32(len(patches))})
	for _, p := range patches {
		if len(p.positions) == 0 || p.width == 0 || p.height == 0 {
			return formatErr("patches", "invalid patch entry")
		}
		tokens = append(tokens,
			entropyToken{ctx: 1, val: p.ref},
			entropyToken{ctx: 3, val: p.x0},
			entropyToken{ctx: 3, val: p.y0},
			entropyToken{ctx: 2, val: p.width - 1},
			entropyToken{ctx: 2, val: p.height - 1},
			entropyToken{ctx: 7, val: uint32(len(p.positions) - 1)},
		)
		for j, pos := range p.positions {
			if pos.x < 0 || pos.y < 0 {
				return formatErr("patches", "negative patch target coordinate")
			}
			if j == 0 {
				tokens = append(tokens, entropyToken{ctx: 4, val: uint32(pos.x)}, entropyToken{ctx: 4, val: uint32(pos.y)})
			} else {
				dx := pos.x - p.positions[j-1].x
				dy := pos.y - p.positions[j-1].y
				tokens = append(tokens, entropyToken{ctx: 6, val: packSigned(dx)}, entropyToken{ctx: 6, val: packSigned(dy)})
			}
			for k := range numExtra + 1 {
				pb := patchBlend{mode: 1}
				if k < len(pos.blending) {
					pb = pos.blending[k]
				}
				tokens = append(tokens, entropyToken{ctx: 5, val: pb.mode})
				if pb.mode > 3 && numExtra > 1 {
					tokens = append(tokens, entropyToken{ctx: 8, val: pb.alphaChannel})
				}
				if pb.mode >= 3 {
					cl := uint32(0)
					if pb.clamp {
						cl = 1
					}
					tokens = append(tokens, entropyToken{ctx: 9, val: cl})
				}
			}
		}
	}
	encodeEntropyStreamPrefix(bw, 10, tokens, []uint8{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, nil)
	return nil
}

// splitMix64 执行单步SplitMix64伪随机混合哈希用于初始化噪声种子状态
// 入参: z 64位输入种子值
// 返回: uint64 混合后的64位哈希值
func splitMix64(z uint64) uint64 {
	z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
	z = (z ^ (z >> 27)) * 0x94D049BB133111EB
	return z ^ (z >> 31)
}

// lookupNoiseLUTF32 按已钳位8点噪声查找表对单精度亮度索引执行线性插值
// 入参: lut 已钳位至[0,1]的8点查找表, diff 相邻表项差分数组, inV 亮度索引值
// 返回: float32 插值后的噪声调幅系数
func lookupNoiseLUTF32(lut *[8]float32, diff *[7]float32, inV float32) float32 {
	if !(inV > 0) {
		return lut[0]
	}
	if inV >= 7.0 {
		return lut[7]
	}
	idx := int(inV)
	return lut[idx] + (inV-float32(idx))*diff[idx]
}

// applyNoiseBandRows 使用可分离5x5盒式高通滤波与纯单精度向量循环并发将噪声行带叠加到目标平面
// 入参: planes 目标通道平面切片, view 噪声行带视图, gh 当前行带高度, lut 已钳位8点查找表, diff 查找表相邻差分, isGray 是否单通道灰度, baseCorrX Y到X相关系数, baseCorrB Y到B相关系数
func applyNoiseBandRows(planes [][]float32, view *noiseBandView, gh int, lut *[8]float32, diff *[7]float32, isGray bool, baseCorrX, baseCorrB float32) {
	w := view.w
	h := view.h
	y0 := view.y0
	const (
		c1      float32 = 1.0 / 128.0
		c2      float32 = 127.0 / 128.0
		kBox    float32 = 0.16
		kCenter float32 = 4.0
		kGain   float32 = 0.22
	)
	sgGray := lut[0]
	p0 := planes[0]
	var p1, p2 []float32
	if !isGray {
		p1 = planes[1]
		p2 = planes[2]
	}
	parallelRows(w, gh, func(ry0, ry1 int) {
		vsBuf := getFilterBuf(3 * w)
		defer putFilterBuf(vsBuf)
		vs0 := vsBuf.data[0:w]
		vs1 := vsBuf.data[w : 2*w]
		vs2 := vsBuf.data[2*w : 3*w]
		for ry := ry0; ry < ry1; ry++ {
			y := y0 + ry
			my0 := mirrorCoord(y-2, h)
			my1 := mirrorCoord(y-1, h)
			my2 := y
			my3 := mirrorCoord(y+1, h)
			my4 := mirrorCoord(y+2, h)
			r00, r01, r02, r03, r04 := view.rowSlice(0, my0), view.rowSlice(0, my1), view.rowSlice(0, my2), view.rowSlice(0, my3), view.rowSlice(0, my4)
			r10, r11, r12, r13, r14 := view.rowSlice(1, my0), view.rowSlice(1, my1), view.rowSlice(1, my2), view.rowSlice(1, my3), view.rowSlice(1, my4)
			r20, r21, r22, r23, r24 := view.rowSlice(2, my0), view.rowSlice(2, my1), view.rowSlice(2, my2), view.rowSlice(2, my3), view.rowSlice(2, my4)
			_ = vs0[w-1]
			_ = vs1[w-1]
			_ = vs2[w-1]
			for x := range w {
				vs0[x] = r00[x] + r01[x] + r02[x] + r03[x] + r04[x]
				vs1[x] = r10[x] + r11[x] + r12[x] + r13[x] + r14[x]
				vs2[x] = r20[x] + r21[x] + r22[x] + r23[x] + r24[x]
			}
			rowOff := y * w
			inStart := min(2, w)
			inEnd := max(inStart, w-2)
			if isGray {
				for x := range inStart {
					x0, x1, x3, x4 := mirrorCoord(x-2, w), mirrorCoord(x-1, w), mirrorCoord(x+1, w), mirrorCoord(x+2, w)
					f0 := (kBox*(vs0[x0]+vs0[x1]+vs0[x]+vs0[x3]+vs0[x4]) - kCenter*r02[x]) * kGain
					f1 := (kBox*(vs1[x0]+vs1[x1]+vs1[x]+vs1[x3]+vs1[x4]) - kCenter*r12[x]) * kGain
					f2 := (kBox*(vs2[x0]+vs2[x1]+vs2[x]+vs2[x3]+vs2[x4]) - kCenter*r22[x]) * kGain
					idx := rowOff + x
					sr := lookupNoiseLUTF32(lut, diff, p0[idx]*6.0)
					nr := (c1*f0 + c2*f2) * sr
					ng := (c1*f1 + c2*f2) * sgGray
					p0[idx] += baseCorrX*(nr+ng) + nr - ng
				}
				for x := inStart; x < inEnd; x++ {
					f0 := (kBox*(vs0[x-2]+vs0[x-1]+vs0[x]+vs0[x+1]+vs0[x+2]) - kCenter*r02[x]) * kGain
					f1 := (kBox*(vs1[x-2]+vs1[x-1]+vs1[x]+vs1[x+1]+vs1[x+2]) - kCenter*r12[x]) * kGain
					f2 := (kBox*(vs2[x-2]+vs2[x-1]+vs2[x]+vs2[x+1]+vs2[x+2]) - kCenter*r22[x]) * kGain
					idx := rowOff + x
					sr := lookupNoiseLUTF32(lut, diff, p0[idx]*6.0)
					nr := (c1*f0 + c2*f2) * sr
					ng := (c1*f1 + c2*f2) * sgGray
					p0[idx] += baseCorrX*(nr+ng) + nr - ng
				}
				for x := inEnd; x < w; x++ {
					x0, x1, x3, x4 := mirrorCoord(x-2, w), mirrorCoord(x-1, w), mirrorCoord(x+1, w), mirrorCoord(x+2, w)
					f0 := (kBox*(vs0[x0]+vs0[x1]+vs0[x]+vs0[x3]+vs0[x4]) - kCenter*r02[x]) * kGain
					f1 := (kBox*(vs1[x0]+vs1[x1]+vs1[x]+vs1[x3]+vs1[x4]) - kCenter*r12[x]) * kGain
					f2 := (kBox*(vs2[x0]+vs2[x1]+vs2[x]+vs2[x3]+vs2[x4]) - kCenter*r22[x]) * kGain
					idx := rowOff + x
					sr := lookupNoiseLUTF32(lut, diff, p0[idx]*6.0)
					nr := (c1*f0 + c2*f2) * sr
					ng := (c1*f1 + c2*f2) * sgGray
					p0[idx] += baseCorrX*(nr+ng) + nr - ng
				}
				continue
			}
			for x := range inStart {
				x0, x1, x3, x4 := mirrorCoord(x-2, w), mirrorCoord(x-1, w), mirrorCoord(x+1, w), mirrorCoord(x+2, w)
				f0 := (kBox*(vs0[x0]+vs0[x1]+vs0[x]+vs0[x3]+vs0[x4]) - kCenter*r02[x]) * kGain
				f1 := (kBox*(vs1[x0]+vs1[x1]+vs1[x]+vs1[x3]+vs1[x4]) - kCenter*r12[x]) * kGain
				f2 := (kBox*(vs2[x0]+vs2[x1]+vs2[x]+vs2[x3]+vs2[x4]) - kCenter*r22[x]) * kGain
				idx := rowOff + x
				xv := p0[idx]
				yv := p1[idx]
				sr := lookupNoiseLUTF32(lut, diff, (yv+xv)*3.0)
				sg := lookupNoiseLUTF32(lut, diff, (yv-xv)*3.0)
				nr := (c1*f0 + c2*f2) * sr
				ng := (c1*f1 + c2*f2) * sg
				sumRG := nr + ng
				p0[idx] = xv + baseCorrX*sumRG + nr - ng
				p1[idx] = yv + sumRG
				p2[idx] += baseCorrB * sumRG
			}
			for x := inStart; x < inEnd; x++ {
				f0 := (kBox*(vs0[x-2]+vs0[x-1]+vs0[x]+vs0[x+1]+vs0[x+2]) - kCenter*r02[x]) * kGain
				f1 := (kBox*(vs1[x-2]+vs1[x-1]+vs1[x]+vs1[x+1]+vs1[x+2]) - kCenter*r12[x]) * kGain
				f2 := (kBox*(vs2[x-2]+vs2[x-1]+vs2[x]+vs2[x+1]+vs2[x+2]) - kCenter*r22[x]) * kGain
				idx := rowOff + x
				xv := p0[idx]
				yv := p1[idx]
				sr := lookupNoiseLUTF32(lut, diff, (yv+xv)*3.0)
				sg := lookupNoiseLUTF32(lut, diff, (yv-xv)*3.0)
				nr := (c1*f0 + c2*f2) * sr
				ng := (c1*f1 + c2*f2) * sg
				sumRG := nr + ng
				p0[idx] = xv + baseCorrX*sumRG + nr - ng
				p1[idx] = yv + sumRG
				p2[idx] += baseCorrB * sumRG
			}
			for x := inEnd; x < w; x++ {
				x0, x1, x3, x4 := mirrorCoord(x-2, w), mirrorCoord(x-1, w), mirrorCoord(x+1, w), mirrorCoord(x+2, w)
				f0 := (kBox*(vs0[x0]+vs0[x1]+vs0[x]+vs0[x3]+vs0[x4]) - kCenter*r02[x]) * kGain
				f1 := (kBox*(vs1[x0]+vs1[x1]+vs1[x]+vs1[x3]+vs1[x4]) - kCenter*r12[x]) * kGain
				f2 := (kBox*(vs2[x0]+vs2[x1]+vs2[x]+vs2[x3]+vs2[x4]) - kCenter*r22[x]) * kGain
				idx := rowOff + x
				xv := p0[idx]
				yv := p1[idx]
				sr := lookupNoiseLUTF32(lut, diff, (yv+xv)*3.0)
				sg := lookupNoiseLUTF32(lut, diff, (yv-xv)*3.0)
				nr := (c1*f0 + c2*f2) * sr
				ng := (c1*f1 + c2*f2) * sg
				sumRG := nr + ng
				p0[idx] = xv + baseCorrX*sumRG + nr - ng
				p1[idx] = yv + sumRG
				p2[idx] += baseCorrB * sumRG
			}
		}
	})
}

// genNoiseBand 按帧分组横块并行生成单条行带的三通道Xorshift128+原始噪声平面
// 入参: w 平面宽度, groupDim 帧分组边长像素数, seed0 帧序号种子, y0 行带起始纵坐标, gh 行带高度, dst 三通道输出缓冲
func genNoiseBand(w, groupDim int, seed0 uint64, y0, gh int, dst [3][]float32) {
	numGX := (w + groupDim - 1) / groupDim
	fillGroup := func(gx int) {
		x0 := gx * groupDim
		gw := min(groupDim, w-x0)
		seed1 := (uint64(x0) << 32) | uint64(y0)
		var s0, s1 [8]uint64
		s0[0] = splitMix64(seed0 + 0x9E3779B97F4A7C15)
		s1[0] = splitMix64(seed1 + 0x9E3779B97F4A7C15)
		for i := 1; i < 8; i++ {
			s0[i] = splitMix64(s0[i-1])
			s1[i] = splitMix64(s1[i-1])
		}
		for c := range 3 {
			dc := dst[c]
			for ry := range gh {
				rowOff := ry*w + x0
				for rx := 0; rx < gw; rx += 16 {
					var batch [8]uint64
					for i := range 8 {
						s1v := s0[i]
						s0v := s1[i]
						batch[i] = s1v + s0v
						s0[i] = s0v
						s1v ^= s1v << 23
						s1[i] = s1v ^ s0v ^ (s1v >> 18) ^ (s0v >> 5)
					}
					rem := min(16, gw-rx)
					for j := range rem {
						var b32 uint32
						if j&1 == 0 {
							b32 = uint32(batch[j>>1])
						} else {
							b32 = uint32(batch[j>>1] >> 32)
						}
						dc[rowOff+rx+j] = math.Float32frombits((b32 >> 9) | 0x3F800000)
					}
				}
			}
		}
	}
	nw := normalizeWorkers(0)
	if numGX <= 1 || nw <= 1 || w*gh < 32768 {
		for gx := range numGX {
			fillGroup(gx)
		}
		return
	}
	if nw > numGX {
		nw = numGX
	}
	runWorkerSlots(nw, func(slot int) {
		for gx := slot; gx < numGX; gx += nw {
			fillGroup(gx)
		}
	})
}

// renderNoise 按帧分组行带流式生成Xorshift128+伪随机噪声并经5x5高通滤波与亮度查找表调幅后叠加到单通道或三通道平面
// 入参: planes 目标通道平面切片（长度1或至少3）, w 平面宽度, h 平面高度, groupDim 帧分组边长像素数, np 噪声参数, visFrameIdx 可见帧序号, invisFrameIdx 不可见帧序号, baseCorrX Y到X通道基础相关系数, baseCorrB Y到B通道基础相关系数
func renderNoise(planes [][]float32, w, h, groupDim int, np noiseParams, visFrameIdx, invisFrameIdx uint64, baseCorrX, baseCorrB float64) {
	if w <= 0 || h <= 0 || len(planes) == 0 {
		return
	}
	hasNoise := false
	for _, v := range np.lut {
		if v != 0 {
			hasNoise = true
			break
		}
	}
	if !hasNoise {
		return
	}
	if groupDim <= 0 {
		groupDim = 256
	}
	seed0 := (visFrameIdx << 32) | invisFrameIdx
	var lut [8]float32
	for i := range 8 {
		lut[i] = clamp01F32(np.lut[i])
	}
	var diff [7]float32
	for i := range 7 {
		diff[i] = lut[i+1] - lut[i]
	}
	isGray := len(planes) < 3
	bx32 := float32(baseCorrX)
	bb32 := float32(baseCorrB)
	if h <= groupDim || groupDim < 4 {
		var rawBufs [3]*float32Buf
		var raw [3][]float32
		for c := range 3 {
			rawBufs[c] = getFilterBuf(w * h)
			raw[c] = rawBufs[c].data
		}
		defer func() {
			for c := range 3 {
				putFilterBuf(rawBufs[c])
			}
		}()
		for y0 := 0; y0 < h; y0 += groupDim {
			gh := min(groupDim, h-y0)
			var sliceDst [3][]float32
			for c := range 3 {
				sliceDst[c] = raw[c][y0*w : (y0+gh)*w]
			}
			genNoiseBand(w, groupDim, seed0, y0, gh, sliceDst)
		}
		view := noiseBandView{cur: raw, w: w, h: h, full: true}
		applyNoiseBandRows(planes, &view, h, &lut, &diff, isGray, bx32, bb32)
		return
	}
	var curBufs, nextBufs, prevBufs [3]*float32Buf
	var curBand, nextBand, prevTail [3][]float32
	for c := range 3 {
		curBufs[c] = getFilterBuf(groupDim * w)
		nextBufs[c] = getFilterBuf(groupDim * w)
		prevBufs[c] = getFilterBuf(2 * w)
		curBand[c] = curBufs[c].data
		nextBand[c] = nextBufs[c].data
		prevTail[c] = prevBufs[c].data
	}
	defer func() {
		for c := range 3 {
			putFilterBuf(curBufs[c])
			putFilterBuf(nextBufs[c])
			putFilterBuf(prevBufs[c])
		}
	}()
	genNoiseBand(w, groupDim, seed0, 0, groupDim, curBand)
	for y0 := 0; y0 < h; y0 += groupDim {
		gh := min(groupDim, h-y0)
		nextY0 := y0 + gh
		nextGH := 0
		if nextY0 < h {
			nextGH = min(groupDim, h-nextY0)
			genNoiseBand(w, groupDim, seed0, nextY0, nextGH, nextBand)
		}
		view := noiseBandView{
			cur:    curBand,
			prev:   prevTail,
			next:   nextBand,
			w:      w,
			h:      h,
			y0:     y0,
			nextY0: nextY0,
		}
		applyNoiseBandRows(planes, &view, gh, &lut, &diff, isGray, bx32, bb32)
		if nextGH > 0 {
			for c := range 3 {
				copy(prevTail[c], curBand[c][(gh-2)*w:gh*w])
			}
			curBand, nextBand = nextBand, curBand
		}
	}
}

// blendFrameToCanvas 将当前解码帧按裁剪偏移、画布重置与混合配置合成到完整画布平面
// 入参: framePlanes 当前帧通道平面切片, fh 帧头配置, hdr 码流头配置, refs 四个参考帧缓冲槽位
// 返回: [][]float32 合成后的完整画布通道平面切片, error 参考帧无效或尺寸不匹配时返回错误
func blendFrameToCanvas(framePlanes [][]float32, fh *frameHeader, hdr *codestreamHeader, refs [4]*refFrameBuffer) ([][]float32, error) {
	imgW := int(hdr.width)
	imgH := int(hdr.height)
	numColor := hdr.colorChannels()
	numExtra := len(hdr.extraChannels)
	totalCh := numColor + numExtra
	fw := int(fh.width)
	fhH := int(fh.height)
	x0 := int(fh.x0)
	y0 := int(fh.y0)
	allReplace := fh.blendingInfo.Mode == BlendReplace
	for e := range numExtra {
		if fh.ecBlendingInfo[e].Mode != BlendReplace {
			allReplace = false
			break
		}
	}
	if fh.fullFrame && allReplace && x0 == 0 && y0 == 0 && fw == imgW && fhH == imgH && len(framePlanes) == totalCh {
		return framePlanes, nil
	}
	out := make([][]float32, totalCh)
	for c := range totalCh {
		out[c] = make([]float32, imgW*imgH)
		var bi BlendingInfo
		if c < numColor {
			bi = fh.blendingInfo
		} else {
			bi = fh.ecBlendingInfo[c-numColor]
		}
		needBg := !fh.fullFrame || bi.Mode != BlendReplace
		if needBg && refs[bi.Source] != nil {
			rb := refs[bi.Source]
			if rb.savedBeforeCT {
				return nil, formatErr("blend", "blending references pre-color-transform frame")
			}
			if rb.width < imgW || rb.height < imgH {
				return nil, formatErr("blend", "blending reference frame smaller than canvas")
			}
			rNumColor := rb.numColor
			if rNumColor <= 0 {
				rNumColor = numColor
			}
			srcCh := c
			if c >= numColor {
				srcCh = rNumColor + (c - numColor)
			} else if srcCh >= rNumColor {
				srcCh = 0
			}
			if srcCh < len(rb.planes) {
				if rb.width == imgW && rb.height == imgH {
					copy(out[c], rb.planes[srcCh])
				} else {
					copyW := min(rb.width, imgW)
					copyH := min(rb.height, imgH)
					for ry := range copyH {
						copy(out[c][ry*imgW:ry*imgW+copyW], rb.planes[srcCh][ry*rb.width:ry*rb.width+copyW])
					}
				}
			}
		}
	}
	startX := int(max(int64(0), int64(x0)))
	startY := int(max(int64(0), int64(y0)))
	endX := int(min(int64(imgW), int64(x0)+int64(fw)))
	endY := int(min(int64(imgH), int64(y0)+int64(fhH)))
	if startX >= endX || startY >= endY {
		return out, nil
	}
	hasAlpha := false
	for _, ec := range hdr.extraChannels {
		if ec.Type == ExtraChannelAlpha {
			hasAlpha = true
			break
		}
	}
	type chBlendPrep struct {
		mode      BlendMode
		clamp     bool
		needAlpha bool
		ac        int
		premul    bool
		isA       bool
		newAPlane []float32
	}
	ecPreps := make([]chBlendPrep, numExtra)
	for e := range numExtra {
		ebi := fh.ecBlendingInfo[e]
		em := ebi.Mode
		var p chBlendPrep
		p.clamp = ebi.Clamp
		if em == BlendBlend || em == BlendMulAdd {
			ac := int(ebi.AlphaChannel)
			if ac < numExtra {
				p.needAlpha = true
				p.ac = ac
				p.premul = hdr.extraChannels[ac].AlphaAssociated
				p.isA = ac == e
				p.newAPlane = framePlanes[numColor+ac]
			} else if !hasAlpha {
				if em == BlendBlend {
					em = BlendReplace
				} else {
					em = BlendAdd
				}
			}
		}
		p.mode = em
		ecPreps[e] = p
	}
	cbi := fh.blendingInfo
	var cPrep chBlendPrep
	cPrep.clamp = cbi.Clamp
	cm := cbi.Mode
	if !hasAlpha {
		if cm == BlendBlend {
			cm = BlendReplace
		} else if cm == BlendMulAdd {
			cm = BlendAdd
		}
	} else if cm == BlendBlend || cm == BlendMulAdd {
		ac := int(cbi.AlphaChannel)
		if ac < numExtra {
			cPrep.needAlpha = true
			cPrep.ac = ac
			cPrep.premul = hdr.extraChannels[ac].AlphaAssociated
			cPrep.newAPlane = framePlanes[numColor+ac]
		}
	}
	cPrep.mode = cm
	spanW := endX - startX
	spanH := endY - startY
	srcX0 := startX - x0
	if numExtra == 0 {
		cmode := cPrep.mode
		cclamp := cPrep.clamp
		parallelRows(spanW, spanH, func(ry0, ry1 int) {
			switch cmode {
			case BlendAdd:
				for ry := ry0; ry < ry1; ry++ {
					y := startY + ry
					dstOff := y*imgW + startX
					srcOff := (y-y0)*fw + srcX0
					for cc := range numColor {
						dRow := out[cc][dstOff : dstOff+spanW]
						sRow := framePlanes[cc][srcOff : srcOff+spanW]
						for i := range spanW {
							dRow[i] = float32(float64(dRow[i]) + float64(sRow[i]))
						}
					}
				}
			case BlendMul:
				for ry := ry0; ry < ry1; ry++ {
					y := startY + ry
					dstOff := y*imgW + startX
					srcOff := (y-y0)*fw + srcX0
					if cclamp {
						for cc := range numColor {
							dRow := out[cc][dstOff : dstOff+spanW]
							sRow := framePlanes[cc][srcOff : srcOff+spanW]
							for i := range spanW {
								dRow[i] = float32(float64(dRow[i]) * clamp01(float64(sRow[i])))
							}
						}
					} else {
						for cc := range numColor {
							dRow := out[cc][dstOff : dstOff+spanW]
							sRow := framePlanes[cc][srcOff : srcOff+spanW]
							for i := range spanW {
								dRow[i] = float32(float64(dRow[i]) * float64(sRow[i]))
							}
						}
					}
				}
			default:
				for ry := ry0; ry < ry1; ry++ {
					y := startY + ry
					dstOff := y*imgW + startX
					srcOff := (y-y0)*fw + srcX0
					for cc := range numColor {
						copy(out[cc][dstOff:dstOff+spanW], framePlanes[cc][srcOff:srcOff+spanW])
					}
				}
			}
		})
		return out, nil
	}
	if numExtra == 1 && hasAlpha && cPrep.needAlpha && cPrep.ac == 0 && cPrep.mode == BlendBlend && numColor == 3 {
		dstR, dstG, dstB, dstA := out[0], out[1], out[2], out[3]
		srcR, srcG, srcB, srcA := framePlanes[0], framePlanes[1], framePlanes[2], framePlanes[3]
		premul := cPrep.premul
		cclamp := cPrep.clamp
		parallelRows(spanW, spanH, func(ry0, ry1 int) {
			for ry := ry0; ry < ry1; ry++ {
				y := startY + ry
				dstOff := y*imgW + startX
				srcOff := (y-y0)*fw + srcX0
				dR := dstR[dstOff : dstOff+spanW]
				dG := dstG[dstOff : dstOff+spanW]
				dB := dstB[dstOff : dstOff+spanW]
				dA := dstA[dstOff : dstOff+spanW]
				sR := srcR[srcOff : srcOff+spanW]
				sG := srcG[srcOff : srcOff+spanW]
				sB := srcB[srcOff : srcOff+spanW]
				sA := srcA[srcOff : srcOff+spanW]
				if premul {
					for i := range spanW {
						oldA := float64(dA[i])
						newA := float64(sA[i])
						if cclamp {
							newA = clamp01(newA)
						}
						if newA == 1.0 && oldA >= 0 && oldA <= 1.0 {
							dR[i] = sR[i]
							dG[i] = sG[i]
							dB[i] = sB[i]
							dA[i] = 1.0
							continue
						}
						oneMinusNewA := 1.0 - newA
						dR[i] = float32(float64(sR[i]) + float64(dR[i])*oneMinusNewA)
						dG[i] = float32(float64(sG[i]) + float64(dG[i])*oneMinusNewA)
						dB[i] = float32(float64(sB[i]) + float64(dB[i])*oneMinusNewA)
						dA[i] = float32(oldA + newA*(1.0-oldA))
					}
				} else {
					for i := range spanW {
						oldA := float64(dA[i])
						newA := float64(sA[i])
						if cclamp {
							newA = clamp01(newA)
						}
						if newA == 0 {
							if oldA > 0 && oldA <= 1.0 {
								continue
							}
							if oldA <= 0 {
								dR[i] = 0
								dG[i] = 0
								dB[i] = 0
								continue
							}
						}
						if newA == 1.0 && oldA >= 0 && oldA <= 1.0 {
							dR[i] = sR[i]
							dG[i] = sG[i]
							dB[i] = sB[i]
							dA[i] = 1.0
							continue
						}
						alpha := oldA + newA*(1.0-oldA)
						dA[i] = float32(alpha)
						if alpha <= 0 {
							dR[i] = 0
							dG[i] = 0
							dB[i] = 0
							continue
						}
						oldW := oldA * (1.0 - newA)
						dR[i] = float32((newA*float64(sR[i]) + oldW*float64(dR[i])) / alpha)
						dG[i] = float32((newA*float64(sG[i]) + oldW*float64(dG[i])) / alpha)
						dB[i] = float32((newA*float64(sB[i]) + oldW*float64(dB[i])) / alpha)
					}
				}
			}
		})
		return out, nil
	}
	parallelRows(spanW, spanH, func(ry0, ry1 int) {
		var oldAlphasBuf [8]float64
		var oldAlphas []float64
		if numExtra <= len(oldAlphasBuf) {
			oldAlphas = oldAlphasBuf[:numExtra]
		} else {
			oldAlphas = make([]float64, numExtra)
		}
		for ry := ry0; ry < ry1; ry++ {
			y := startY + ry
			sy := y - y0
			dstRow := y * imgW
			srcRow := sy * fw
			for x := startX; x < endX; x++ {
				sx := x - x0
				di := dstRow + x
				si := srcRow + sx
				for e := range numExtra {
					oldAlphas[e] = float64(out[numColor+e][di])
				}
				for e := range numExtra {
					p := &ecPreps[e]
					ch := numColor + e
					var eOldA, eNewA float64
					if p.needAlpha {
						eOldA = oldAlphas[p.ac]
						eNewA = float64(p.newAPlane[si])
					}
					out[ch][di] = float32(blendSample(p.mode, float64(out[ch][di]), float64(framePlanes[ch][si]), eOldA, eNewA, p.premul, p.isA, p.clamp))
				}
				var cOldA, cNewA float64
				if cPrep.needAlpha {
					cOldA = oldAlphas[cPrep.ac]
					cNewA = float64(cPrep.newAPlane[si])
				}
				for cc := range numColor {
					out[cc][di] = float32(blendSample(cPrep.mode, float64(out[cc][di]), float64(framePlanes[cc][si]), cOldA, cNewA, cPrep.premul, false, cPrep.clamp))
				}
				if hasAlpha && cPrep.mode == BlendBlend && cPrep.needAlpha {
					out[numColor+cPrep.ac][di] = float32(blendSample(BlendBlend, cOldA, cNewA, cOldA, cNewA, cPrep.premul, true, cPrep.clamp))
				}
			}
		}
	})
	return out, nil
}

// renderSpotColors 按ISO/IEC 18181-1与libjxl规则将扩展通道中的专色按不透明度叠加混合到主画布
// 入参: planes 画布通道平面切片, hdr 码流头配置, isLinear 当前主色平面是否处于未转ICC的线性光空间
func renderSpotColors(planes [][]float32, hdr *codestreamHeader, isLinear bool) {
	numColor := hdr.colorChannels()
	if len(planes) < numColor {
		return
	}
	n := len(planes[0])
	ce := hdr.colorEncoding
	it := hdr.toneMapping.IntensityTarget
	if it <= 0 {
		it = 255.0
	}
	isXYB := !ce.WantICC && ce.ColorSpace == ColorSpaceXYB && numColor == 3
	hasActiveSpot := false
	for e, ec := range hdr.extraChannels {
		if ec.Type == ExtraChannelSpotColor && numColor+e < len(planes) && ec.SpotColor[3] != 0 {
			hasActiveSpot = true
			break
		}
	}
	if !hasActiveSpot {
		return
	}
	needLinearWrap := !isLinear && !isXYB && !ce.WantICC && (ce.HaveGamma || (ce.TransferFunction != TransferLinear && ce.TransferFunction != TransferUnknown))
	if needLinearWrap {
		if numColor == 1 {
			applyTransferEOTF(planes[0], nil, nil, ce, it)
		} else {
			applyTransferEOTF(planes[0], planes[1], planes[2], ce, it)
		}
	}
	for e, ec := range hdr.extraChannels {
		if ec.Type != ExtraChannelSpotColor || numColor+e >= len(planes) {
			continue
		}
		sPlane := planes[numColor+e]
		sol := float64(ec.SpotColor[3])
		if sol == 0 {
			continue
		}
		sr := float64(ec.SpotColor[0])
		sg := float64(ec.SpotColor[1])
		sb := float64(ec.SpotColor[2])
		if isXYB {
			lr := []float32{float32(sr)}
			lg := []float32{float32(sg)}
			lb := []float32{float32(sb)}
			xp, yp, bp := linearSRGBToXYB(lr, lg, lb, hdr.opsinMatrix, it)
			scaleXYBPlanes(xp, yp, bp)
			sr, sg, sb = float64(xp[0]), float64(yp[0]), float64(bp[0])
		}
		if numColor == 1 {
			sy := 0.21263900587151036*sr + 0.71516867876775593*sg + 0.07219231536073371*sb
			for i := range n {
				mix := float64(sPlane[i]) * sol
				planes[0][i] = float32(mix*sy + (1.0-mix)*float64(planes[0][i]))
			}
			continue
		}
		for i := range n {
			mix := float64(sPlane[i]) * sol
			inv := 1.0 - mix
			planes[0][i] = float32(mix*sr + inv*float64(planes[0][i]))
			planes[1][i] = float32(mix*sg + inv*float64(planes[1][i]))
			planes[2][i] = float32(mix*sb + inv*float64(planes[2][i]))
		}
	}
	if needLinearWrap {
		if numColor == 1 {
			applyTransferOETF(planes[0], nil, nil, ce, it)
		} else {
			applyTransferOETF(planes[0], planes[1], planes[2], ce, it)
		}
	}
}

// patchBlendMode 将补丁规范混合模式编号映射为标准BlendMode及前景背景交换标志
// 入参: mode 补丁混合模式编号（1至7）
// 返回: BlendMode 对应的标准混合模式, bool 是否交换背景与前景操作数
func patchBlendMode(mode uint32) (BlendMode, bool) {
	switch mode {
	case 2:
		return BlendAdd, false
	case 3:
		return BlendMul, false
	case 4:
		return BlendBlend, false
	case 5:
		return BlendBlend, true
	case 6:
		return BlendMulAdd, false
	case 7:
		return BlendMulAdd, true
	default:
		return BlendReplace, false
	}
}

// rowSlice 按全局镜像行号零分配返回目标通道对应的源行切片
// 入参: c 噪声通道序号（0至2）, my 经边界镜像后的全局行号
// 返回: []float32 长度为w的源噪声行切片
func (v *noiseBandView) rowSlice(c, my int) []float32 {
	if v.full {
		off := my * v.w
		return v.cur[c][off : off+v.w]
	}
	if my >= v.y0 && my < v.nextY0 {
		off := (my - v.y0) * v.w
		return v.cur[c][off : off+v.w]
	}
	if my < v.y0 {
		off := (my - (v.y0 - 2)) * v.w
		return v.prev[c][off : off+v.w]
	}
	off := (my - v.nextY0) * v.w
	return v.next[c][off : off+v.w]
}
