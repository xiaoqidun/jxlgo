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
	"encoding/binary"
	"image"
	"math"
	"math/bits"
	"runtime"
	"sort"
	"sync"
	"sync/atomic"
)

// modTransformRCT、modTransformPalette、modTransformSqueeze与池化分桶常量定义Modular可逆变换与缓冲池参数
const (
	modTransformRCT     = 0
	modTransformPalette = 1
	modTransformSqueeze = 2
	modIntPoolMinBits   = 10
	modIntPoolMaxBits   = 24
	modIntPoolBuckets   = modIntPoolMaxBits - modIntPoolMinBits + 1
	modIntPoolMaxLen    = 1 << modIntPoolMaxBits
	wpPoolMaxStride     = 65536
)

// kDeltaPalette 保存Modular调色板变换的72组预设增量颜色偏移表
var kDeltaPalette = [72][3]int32{
	{0, 0, 0}, {4, 4, 4}, {11, 0, 0}, {0, 0, -13}, {0, -12, 0}, {-10, -10, -10},
	{-18, -18, -18}, {-27, -27, -27}, {-18, -18, 0}, {0, 0, -32}, {-32, 0, 0}, {-37, -37, -37},
	{0, -32, -32}, {24, 24, 45}, {50, 50, 50}, {-45, -24, -24}, {-24, -45, -45}, {0, -24, -24},
	{-34, -34, 0}, {-24, 0, -24}, {-45, -45, -24}, {64, 64, 64}, {-32, 0, -32}, {0, -32, 0},
	{-32, 0, 32}, {-24, -45, -24}, {45, 24, 45}, {24, -24, -45}, {-45, -24, 24}, {80, 80, 80},
	{64, 0, 0}, {0, 0, -64}, {0, -64, -64}, {-24, -24, 45}, {96, 96, 96}, {64, 64, 0},
	{45, -24, -24}, {34, -34, 0}, {112, 112, 112}, {24, -45, -45}, {45, 45, -24}, {0, -32, 32},
	{24, -24, 45}, {0, 96, 96}, {45, -24, 24}, {24, -45, -24}, {-24, -45, 24}, {0, -64, 0},
	{96, 0, 0}, {128, 128, 128}, {64, 0, 64}, {144, 144, 144}, {96, 96, 0}, {-36, -36, 36},
	{45, -24, -45}, {45, -45, -24}, {0, 0, -96}, {0, 128, 128}, {0, 96, 0}, {45, 24, -45},
	{-128, 0, 0}, {24, -45, 24}, {-45, 24, -45}, {64, 0, -64}, {64, -64, -64}, {96, 0, 96},
	{45, -45, 24}, {24, 45, -45}, {64, 64, -64}, {128, 128, 0}, {0, 0, -128}, {-24, 45, -45},
}

// wpDivLUT与对象池保存加权预测器定点倒数表、交织WP状态池及Squeeze双缓冲整数平面对象池
var (
	wpDivLUT = func() [128]int64 {
		var lut [128]int64
		for i := 1; i <= 64; i++ {
			lut[i] = (1 << 24) / int64(i)
		}
		return lut
	}()
	wpStatePool     sync.Pool
	modInt32Pools   [modIntPoolBuckets]sync.Pool
	modTokenPools   [ansEncPoolBuckets]sync.Pool
	modTreeWorkPool sync.Pool
	modNLog2NOnce   sync.Once
	modNLog2NTab    [16385]float64
)

// modTreeWork 封装Modular数据驱动决策树构建期间可复用的SoA属性列、位宽列与分区工作切片
type modTreeWork struct {
	props      [8][]int32
	bits       [5][]uint8
	valsBuf    []int32
	scratchI32 []int32
	scratchU8  []uint8
}

// modTokenBuf 封装可按分桶池化的Modular熵令牌切片容器
type modTokenBuf struct {
	data []entropyToken
}

// wpParams 表示Modular加权预测器的权重与误差反馈系数参数
type wpParams struct {
	p1  int64
	p2  int64
	p3a int64
	p3b int64
	p3c int64
	p3d int64
	p3e int64
	w   [4]int64
}

// maNode 表示Modular元自适应决策树的内部决策节点或叶节点
type maNode struct {
	property   int32
	value      int32
	left       uint32
	right      uint32
	ctx        uint32
	predictor  uint8
	offset     int32
	multiplier int32
}

// maTree 表示Modular元自适应决策树及其关联熵解码器与静态属性预测器掩码
type maTree struct {
	nodes             []maNode
	ed                *entropyDecoder
	usesWP            bool
	usesPrevRefs      bool
	hasChOrStreamProp bool
	maxProperty       int32
	usedPropMask      uint32
	usedPredMask      uint16
}

// squeezeParam 表示单步Squeeze小波变换的方向、原地标志及通道范围参数
type squeezeParam struct {
	horizontal bool
	inPlace    bool
	beginC     int
	numC       int
}

// modularTransform 表示单个Modular可逆变换及其具体参数配置
type modularTransform struct {
	id         int
	beginC     int
	rctType    int
	numC       int
	nbColours  int
	nbDeltas   int
	dPred      uint8
	prevNbMeta int
	sp         []squeezeParam
}

// modularChannel 表示单个Modular整数通道的尺寸、移位、量化步长、残差标记及像素缓冲数据
type modularChannel struct {
	w          int
	h          int
	hshift     int
	vshift     int
	resShift   int
	quantStep  int32
	decoded    bool
	isResidual bool
	data       []int32
}

// modularImage 表示Modular子流或全局图像中的元通道、图像通道、变换序列及预测参数
type modularImage struct {
	nbMetaChannels int
	channels       []modularChannel
	transforms     []modularTransform
	wp             wpParams
	bitDepth       int
	usePool        bool
	poolBufs       []*int32Buf
}

// wpRowElem 将主预测器误差与四个子预测器绝对误差交织存储以提升逐像素缓存局部性
type wpRowElem struct {
	err int32
	sub [4]uint32
}

// wpState 保存加权预测器逐行扫描期间的交织行误差缓冲与子预测器状态
type wpState struct {
	params   wpParams
	w        int
	stride   int
	rows     []wpRowElem
	curOff   int
	prevOff  int
	lastPred int64
	lastSub  [4]int64
}

// prevRefPlan 描述被MA决策树实际引用的单个前序参考通道及其属性槽位配置
type prevRefPlan struct {
	data     []int32
	propBase int
	needVal  bool
	needGrad bool
}

// modularEncodeConfig 表示Modular子流编码时启用的变换、预测、量化与熵编码开关配置
type modularEncodeConfig struct {
	useRCT          bool
	autoRCT         bool
	usePalette      bool
	useDeltaPalette bool
	useSqueeze      bool
	useWP           bool
	useMultiLeafMA  bool
	useCrossChannel bool
	useLZ77         bool
	maMaxDepth      int
	maSplitGain     float64
	predictor       uint8
	quantSteps      []int32
	useANS          bool
	lfDequant       *[3]float32
	workers         int
}

// maTreeBuildNode 表示数据驱动元自适应决策树构建过程中的临时二叉树节点
type maTreeBuildNode struct {
	prop  int32
	val   int32
	pred  uint8
	mul   int32
	left  *maTreeBuildNode
	right *maTreeBuildNode
}

// defaultWPParams 返回JXL规范定义的默认加权预测器参数
// 返回: wpParams 默认加权预测器参数
func defaultWPParams() wpParams {
	return wpParams{
		p1: 16, p2: 10, p3a: 7, p3b: 7, p3c: 7, p3d: 0, p3e: 0,
		w: [4]int64{13, 12, 12, 12},
	}
}

// readWPHeader 从位读取器解析加权预测器头部参数，使用默认配置时直接返回默认值
// 入参: br 源位读取器
// 返回: wpParams 解析得到的加权预测器参数, error 读取错误
func readWPHeader(br *bitReader) (wpParams, error) {
	wp := defaultWPParams()
	def, err := br.readBool()
	if err != nil {
		return wp, err
	}
	if def {
		return wp, nil
	}
	read5 := func() (int64, error) {
		v, err := br.readBits(5)
		return int64(v), err
	}
	read4 := func() (int64, error) {
		v, err := br.readBits(4)
		return int64(v), err
	}
	if wp.p1, err = read5(); err != nil {
		return wp, err
	}
	if wp.p2, err = read5(); err != nil {
		return wp, err
	}
	if wp.p3a, err = read5(); err != nil {
		return wp, err
	}
	if wp.p3b, err = read5(); err != nil {
		return wp, err
	}
	if wp.p3c, err = read5(); err != nil {
		return wp, err
	}
	if wp.p3d, err = read5(); err != nil {
		return wp, err
	}
	if wp.p3e, err = read5(); err != nil {
		return wp, err
	}
	for i := range 4 {
		if wp.w[i], err = read4(); err != nil {
			return wp, err
		}
	}
	return wp, nil
}

// decodeMATreeCtx 在上下文取消控制下解码Modular元自适应决策树并初始化叶节点熵解码器
// 入参: ctx 用于取消控制的上下文, br 源位读取器
// 返回: *maTree 解码完成的决策树, error 取消、解码或结构校验错误
func decodeMATreeCtx(ctx context.Context, br *bitReader) (*maTree, error) {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	edTree, err := newEntropyDecoderCtx(ctx, br, 6)
	if err != nil {
		return nil, err
	}
	defer edTree.release()
	if sym, ok := edTree.singleSymbol(1); ok && sym > 0 {
		return nil, formatErr("modular", "degenerate infinite MA tree")
	}
	var nodes []maNode
	ctxID := uint32(0)
	nodesLeft := 1
	usesWP := false
	usesPrevRefs := false
	hasChOrStreamProp := false
	maxProp := int32(-1)
	var usedPropMask uint32
	var usedPredMask uint16
	for nodesLeft > 0 {
		if len(nodes)&255 == 0 {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
		}
		nodesLeft--
		propU, err := edTree.readUint(br, 1)
		if err != nil {
			return nil, err
		}
		if propU > 256 {
			return nil, formatErrf("modular", "invalid MA tree property %d", propU)
		}
		prop := int32(propU) - 1
		if prop >= 0 {
			if prop > maxProp {
				maxProp = prop
			}
			if prop < 16 {
				usedPropMask |= 1 << uint(prop)
			} else {
				usesPrevRefs = true
			}
			if prop == 0 || prop == 1 {
				hasChOrStreamProp = true
			}
			if prop == 15 {
				usesWP = true
			}
			valU, err := edTree.readUint(br, 0)
			if err != nil {
				return nil, err
			}
			splitVal := unpackSigned(valU)
			left := uint32(len(nodes) + nodesLeft + 1)
			right := left + 1
			nodes = append(nodes, maNode{
				property: prop,
				value:    splitVal,
				left:     left,
				right:    right,
			})
			nodesLeft += 2
		} else {
			pred, err := edTree.readUint(br, 2)
			if err != nil {
				return nil, err
			}
			if pred > 13 {
				return nil, formatErrf("modular", "invalid predictor %d", pred)
			}
			usedPredMask |= 1 << uint(pred)
			if pred == 6 {
				usesWP = true
			}
			offU, err := edTree.readUint(br, 3)
			if err != nil {
				return nil, err
			}
			mulLog, err := edTree.readUint(br, 4)
			if err != nil {
				return nil, err
			}
			if mulLog > 30 {
				return nil, formatErrf("modular", "invalid mul_log %d", mulLog)
			}
			mulBits, err := edTree.readUint(br, 5)
			if err != nil {
				return nil, err
			}
			maxMulBits := (uint64(1) << (31 - mulLog)) - 2
			if uint64(mulBits) > maxMulBits {
				return nil, formatErr("modular", "mul_bits out of range")
			}
			mul := int32((mulBits + 1) << mulLog)
			nodes = append(nodes, maNode{
				property:   -1,
				ctx:        ctxID,
				predictor:  uint8(pred),
				offset:     unpackSigned(offU),
				multiplier: mul,
			})
			ctxID++
		}
	}
	if err := edTree.finish(br); err != nil {
		return nil, err
	}
	if maxProp >= 0 {
		mins := make([]int32, maxProp+1)
		maxs := make([]int32, maxProp+1)
		for i := range mins {
			mins[i] = math.MinInt32
			maxs[i] = math.MaxInt32
		}
		type dfsItem struct {
			nodeIdx uint32
			prop    int32
			val     int32
			action  uint8
		}
		stack := []dfsItem{{nodeIdx: 0}}
		steps := 0
		for len(stack) > 0 {
			if steps&1023 == 0 {
				if err := ctx.Err(); err != nil {
					return nil, err
				}
			}
			steps++
			top := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			switch top.action {
			case 1:
				mins[top.prop] = top.val
				continue
			case 2:
				maxs[top.prop] = top.val
				continue
			case 3:
				maxs[top.prop] = top.val
			}
			nd := nodes[top.nodeIdx]
			if nd.property < 0 {
				continue
			}
			p := nd.property
			if nd.value < mins[p] || nd.value >= maxs[p] {
				return nil, formatErr("modular", "MA tree split value out of property bounds")
			}
			stack = append(stack,
				dfsItem{prop: p, val: maxs[p], action: 2},
				dfsItem{nodeIdx: nd.right, prop: p, val: nd.value, action: 3},
				dfsItem{prop: p, val: mins[p], action: 1},
				dfsItem{nodeIdx: nd.left},
			)
			mins[p] = nd.value + 1
		}
	}
	numLeaves := (len(nodes) + 1) / 2
	edData, err := newEntropyDecoderCtx(ctx, br, numLeaves)
	if err != nil {
		return nil, err
	}
	return &maTree{
		nodes:             nodes,
		ed:                edData,
		usesWP:            usesWP,
		usesPrevRefs:      usesPrevRefs,
		hasChOrStreamProp: hasChOrStreamProp,
		maxProperty:       maxProp,
		usedPropMask:      usedPropMask,
		usedPredMask:      usedPredMask,
	}, nil
}

// readModularTransform 从位读取器解析单个RCT、Palette或Squeeze变换头
// 入参: br 源位读取器
// 返回: modularTransform 解析得到的变换描述, error 读取或参数校验错误
func readModularTransform(br *bitReader) (modularTransform, error) {
	idVal, err := br.readBits(2)
	if err != nil {
		return modularTransform{}, err
	}
	tr := modularTransform{id: int(idVal)}
	if tr.id > 2 {
		return tr, formatErrf("modular", "invalid transform id %d", tr.id)
	}
	if tr.id != modTransformSqueeze {
		bc, err := br.readU32(0, 3, 8, 6, 72, 10, 1096, 13)
		if err != nil {
			return tr, err
		}
		tr.beginC = int(bc)
	}
	switch tr.id {
	case modTransformRCT:
		rt, err := br.readU32(6, 0, 0, 2, 2, 4, 10, 6)
		if err != nil {
			return tr, err
		}
		if rt >= 42 {
			return tr, formatErrf("modular", "invalid rct_type %d", rt)
		}
		tr.rctType = int(rt)
	case modTransformPalette:
		nc, err := br.readU32(1, 0, 3, 0, 4, 0, 1, 13)
		if err != nil {
			return tr, err
		}
		tr.numC = int(nc)
		nbCol, err := br.readU32(0, 8, 256, 10, 1280, 12, 5376, 16)
		if err != nil {
			return tr, err
		}
		tr.nbColours = int(nbCol)
		nbDel, err := br.readU32(0, 0, 1, 8, 257, 10, 1281, 16)
		if err != nil {
			return tr, err
		}
		tr.nbDeltas = int(nbDel)
		dp, err := br.readBits(4)
		if err != nil {
			return tr, err
		}
		if dp > 13 {
			return tr, formatErrf("modular", "invalid palette d_pred %d", dp)
		}
		tr.dPred = uint8(dp)
	case modTransformSqueeze:
		numSq, err := br.readU32(0, 0, 1, 4, 9, 6, 41, 8)
		if err != nil {
			return tr, err
		}
		if numSq > 0 {
			tr.sp = make([]squeezeParam, numSq)
			for i := range numSq {
				horiz, err := br.readBool()
				if err != nil {
					return tr, err
				}
				inPlace, err := br.readBool()
				if err != nil {
					return tr, err
				}
				bc, err := br.readU32(0, 3, 8, 6, 72, 10, 1096, 13)
				if err != nil {
					return tr, err
				}
				nc, err := br.readU32(1, 0, 2, 0, 3, 0, 4, 4)
				if err != nil {
					return tr, err
				}
				tr.sp[i] = squeezeParam{
					horizontal: horiz,
					inPlace:    inPlace,
					beginC:     int(bc),
					numC:       int(nc),
				}
			}
		}
	}
	return tr, nil
}

// defaultSqueezeParams 根据Modular图像当前非元通道尺寸生成JXL默认Squeeze变换步骤序列
// 入参: mi 目标Modular图像
// 返回: []squeezeParam 默认Squeeze变换参数列表
func defaultSqueezeParams(mi *modularImage) []squeezeParam {
	first := mi.nbMetaChannels
	count := len(mi.channels) - first
	if count <= 0 {
		return nil
	}
	w := mi.channels[first].w
	h := mi.channels[first].h
	var sp []squeezeParam
	if count > 2 && mi.channels[first+1].w == w && mi.channels[first+1].h == h {
		sp = append(sp,
			squeezeParam{horizontal: true, inPlace: false, beginC: first + 1, numC: 2},
			squeezeParam{horizontal: false, inPlace: false, beginC: first + 1, numC: 2},
		)
	}
	if h >= w && h > 8 {
		sp = append(sp, squeezeParam{horizontal: false, inPlace: true, beginC: first, numC: count})
		h = (h + 1) / 2
	}
	for w > 8 || h > 8 {
		if w > 8 {
			sp = append(sp, squeezeParam{horizontal: true, inPlace: true, beginC: first, numC: count})
			w = (w + 1) / 2
		}
		if h > 8 {
			sp = append(sp, squeezeParam{horizontal: false, inPlace: true, beginC: first, numC: count})
			h = (h + 1) / 2
		}
	}
	return sp
}

// applyTransformMeta 在解码像素前应用变换对通道布局、尺寸与元通道数量的影响
// 入参: mi 目标Modular图像, tr 待应用元数据的变换描述
// 返回: error 通道范围越界或尺寸不匹配错误
func applyTransformMeta(mi *modularImage, tr *modularTransform) error {
	switch tr.id {
	case modTransformRCT:
		if tr.beginC < 0 || tr.beginC+3 > len(mi.channels) {
			return formatErr("modular", "RCT channel range out of bounds")
		}
		if tr.beginC < mi.nbMetaChannels && tr.beginC+3 > mi.nbMetaChannels {
			return formatErr("modular", "RCT crosses meta channel boundary")
		}
		w0, h0 := mi.channels[tr.beginC].w, mi.channels[tr.beginC].h
		hs0, vs0 := mi.channels[tr.beginC].hshift, mi.channels[tr.beginC].vshift
		for k := 1; k < 3; k++ {
			ch := mi.channels[tr.beginC+k]
			if ch.w != w0 || ch.h != h0 || ch.hshift != hs0 || ch.vshift != vs0 {
				return formatErr("modular", "RCT channel dimensions mismatch")
			}
		}
	case modTransformPalette:
		endC := tr.beginC + tr.numC - 1
		if tr.numC <= 0 || tr.beginC < 0 || endC >= len(mi.channels) {
			return formatErr("modular", "Palette channel range out of bounds")
		}
		tr.prevNbMeta = mi.nbMetaChannels
		if tr.beginC < mi.nbMetaChannels {
			if endC >= mi.nbMetaChannels {
				return formatErr("modular", "Palette crosses meta channel boundary")
			}
			mi.nbMetaChannels += 2 - tr.numC
		} else {
			mi.nbMetaChannels++
		}
		w0, h0 := mi.channels[tr.beginC].w, mi.channels[tr.beginC].h
		hs0, vs0 := mi.channels[tr.beginC].hshift, mi.channels[tr.beginC].vshift
		for c := tr.beginC + 1; c <= endC; c++ {
			ch := mi.channels[c]
			if ch.w != w0 || ch.h != h0 || ch.hshift != hs0 || ch.vshift != vs0 {
				return formatErr("modular", "Palette channel dimensions mismatch")
			}
		}
		palW := tr.nbColours + tr.nbDeltas
		hiP, palSize := bits.Mul64(uint64(palW), uint64(tr.numC))
		if hiP != 0 || palSize > uint64(int(^uint(0)>>1)) {
			return formatErr("modular", "Palette meta channel size overflow")
		}
		meta := modularChannel{w: palW, h: tr.numC, hshift: -1, vshift: -1}
		idxCh := modularChannel{w: w0, h: h0, hshift: hs0, vshift: vs0}
		next := make([]modularChannel, 0, len(mi.channels)-tr.numC+2)
		next = append(next, meta)
		next = append(next, mi.channels[:tr.beginC]...)
		next = append(next, idxCh)
		next = append(next, mi.channels[endC+1:]...)
		mi.channels = next
	case modTransformSqueeze:
		tr.prevNbMeta = mi.nbMetaChannels
		if len(tr.sp) == 0 {
			tr.sp = defaultSqueezeParams(mi)
		}
		for _, p := range tr.sp {
			begin := p.beginC
			end := begin + p.numC - 1
			if p.numC <= 0 || begin < 0 || end >= len(mi.channels) {
				return formatErr("modular", "Squeeze channel range out of bounds")
			}
			if begin < mi.nbMetaChannels {
				if !p.inPlace || end >= mi.nbMetaChannels {
					return formatErr("modular", "invalid meta channel squeeze")
				}
				mi.nbMetaChannels += p.numC
			}
			r := len(mi.channels)
			if p.inPlace {
				r = end + 1
			}
			res := make([]modularChannel, p.numC)
			for c := begin; c <= end; c++ {
				ch := &mi.channels[c]
				if (p.horizontal && ch.hshift > 30) || (!p.horizontal && ch.vshift > 30) {
					return formatErr("modular", "squeeze shift exceeds 30")
				}
				w, h := ch.w, ch.h
				if w <= 0 || h <= 0 {
					return formatErr("modular", "invalid squeeze channel size")
				}
				if p.horizontal {
					ch.w = (w + 1) / 2
					if ch.hshift >= 0 {
						ch.hshift++
					}
					res[c-begin] = modularChannel{w: w / 2, h: h, hshift: ch.hshift, vshift: ch.vshift, resShift: ch.hshift, isResidual: true}
				} else {
					ch.h = (h + 1) / 2
					if ch.vshift >= 0 {
						ch.vshift++
					}
					res[c-begin] = modularChannel{w: w, h: h / 2, hshift: ch.hshift, vshift: ch.vshift, resShift: ch.vshift, isResidual: true}
				}
			}
			next := make([]modularChannel, 0, len(mi.channels)+len(res))
			next = append(next, mi.channels[:r]...)
			next = append(next, res...)
			next = append(next, mi.channels[r:]...)
			mi.channels = next
		}
	}
	return nil
}

// mulShift24 计算有符号64位整数与正乘数相乘后算术右移24位的防溢出结果
// 入参: a 有符号被乘数, b 正整数乘数
// 返回: int64 乘积算术右移24位的结果
func mulShift24(a, b int64) int64 {
	if a == 0 || b == 0 {
		return 0
	}
	neg := a < 0
	var ua uint64
	if neg {
		ua = uint64(-a)
	} else {
		ua = uint64(a)
	}
	hi, lo := bits.Mul64(ua, uint64(b))
	q := (hi << 40) | (lo >> 24)
	if !neg {
		return int64(q)
	}
	if lo&((1<<24)-1) != 0 {
		return -int64(q) - 1
	}
	return -int64(q)
}

// modInt32Bucket 计算整数平面长度对应的对象池分桶编号，超出上限返回-1
// 入参: n int32元素数量
// 返回: int 分桶索引（-1表示不可池化）
func modInt32Bucket(n int) int {
	if n <= 0 || n > modIntPoolMaxLen {
		return -1
	}
	b := bits.Len(uint(n - 1))
	if b < modIntPoolMinBits {
		return 0
	}
	return b - modIntPoolMinBits
}

// getModInt32Buf 从分桶对象池获取或分配长度为n的临时int32切片缓冲
// 入参: n 所需int32元素数量
// 返回: *int32Buf 可用的整数缓冲指针
func getModInt32Buf(n int) *int32Buf {
	if idx := modInt32Bucket(n); idx >= 0 {
		if b, ok := modInt32Pools[idx].Get().(*int32Buf); ok {
			if cap(b.data) >= n {
				b.data = b.data[:n]
				return b
			}
			modInt32Pools[idx].Put(b)
		}
	}
	return &int32Buf{data: make([]int32, n)}
}

// putModInt32Buf 按容量上限将临时int32切片缓冲归还对应分桶对象池
// 入参: b 待归还的整数缓冲指针
func putModInt32Buf(b *int32Buf) {
	if b == nil {
		return
	}
	c := cap(b.data)
	if idx := modInt32Bucket(c); idx >= 0 {
		b.data = b.data[:c]
		modInt32Pools[idx].Put(b)
	}
}

// allocModularChannel 为Modular通道分配像素缓冲，启用对象池时借用分桶缓冲并按需清零
// 入参: mi 所属Modular图像, ch 目标通道指针, zero 为真时将复用缓冲清零
func allocModularChannel(mi *modularImage, ch *modularChannel, zero bool) {
	n := ch.w * ch.h
	if n <= 0 {
		return
	}
	if mi != nil && mi.usePool {
		b := getModInt32Buf(n)
		if zero {
			clear(b.data)
		}
		mi.poolBufs = append(mi.poolBufs, b)
		ch.data = b.data
		return
	}
	ch.data = make([]int32, n)
}

// getWPState 从对象池获取并重置交织行结构的加权预测器状态
// 入参: params 加权预测器参数, width 通道行宽
// 返回: *wpState 初始化完成的加权预测器状态
func getWPState(params wpParams, width int) *wpState {
	stride := width + 4
	need := 2 * stride
	if st, ok := wpStatePool.Get().(*wpState); ok {
		st.params = params
		st.w = width
		st.stride = stride
		st.curOff = 0
		st.prevOff = stride
		st.lastPred = 0
		st.lastSub = [4]int64{}
		if cap(st.rows) >= need {
			st.rows = st.rows[:need]
			clear(st.rows)
			return st
		}
		st.rows = make([]wpRowElem, need)
		return st
	}
	return &wpState{
		params:  params,
		w:       width,
		stride:  stride,
		rows:    make([]wpRowElem, need),
		curOff:  0,
		prevOff: stride,
	}
}

// putWPState 按行宽上限将加权预测器状态归还对象池复用
// 入参: st 待归还的加权预测器状态指针
func putWPState(st *wpState) {
	if st == nil || cap(st.rows) > 2*wpPoolMaxStride {
		return
	}
	wpStatePool.Put(st)
}

// newWPState 按指定参数与通道宽度初始化交织行结构的加权预测器状态
// 入参: params 加权预测器参数, width 通道行宽
// 返回: *wpState 初始化完成的加权预测器状态
func newWPState(params wpParams, width int) *wpState {
	stride := width + 4
	return &wpState{
		params:  params,
		w:       width,
		stride:  stride,
		rows:    make([]wpRowElem, 2*stride),
		curOff:  0,
		prevOff: stride,
	}
}

// abs64 使用无分支位运算计算64位有符号整数的绝对值
// 入参: v 输入整数
// 返回: int64 非负绝对值
func abs64(v int64) int64 {
	m := v >> 63
	return (v ^ m) - m
}

// absInt32Safe 计算64位有符号整数的绝对值并饱和钳制到int32上限以防止MinInt32回绕
// 入参: v 输入整数
// 返回: int32 非负饱和绝对值
func absInt32Safe(v int64) int32 {
	a := abs64(v)
	if a > math.MaxInt32 {
		return math.MaxInt32
	}
	return int32(a)
}

// clamp64 将64位有符号整数钳制在指定闭区间内
// 入参: v 待钳制整数, lo 下界值, hi 上界值
// 返回: int64 钳制后的整数值
func clamp64(v, lo, hi int64) int64 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

// modNeighbors 按JXL边界回退规则提取Modular像素预测所需的七个邻域样本值
// 入参: data 通道像素切片, w 通道宽度, x 当前像素横坐标, y 当前像素纵坐标
// 返回: int64 左邻像素W, int64 上邻像素N, int64 左上邻像素NW, int64 右上邻像素NE, int64 上两行像素NN, int64 右上两列像素NEE, int64 左两列像素WW
func modNeighbors(data []int32, w, x, y int) (wv, nv, nwv, nev, nnv, neev, wwv int64) {
	if x > 0 {
		wv = int64(data[y*w+x-1])
	} else if y > 0 {
		wv = int64(data[(y-1)*w+x])
	}
	if y > 0 {
		nv = int64(data[(y-1)*w+x])
	} else {
		nv = wv
	}
	if x > 0 && y > 0 {
		nwv = int64(data[(y-1)*w+x-1])
	} else {
		nwv = wv
	}
	if x+1 < w && y > 0 {
		nev = int64(data[(y-1)*w+x+1])
	} else {
		nev = nv
	}
	if y > 1 {
		nnv = int64(data[(y-2)*w+x])
	} else {
		nnv = nv
	}
	if x+2 < w && y > 0 {
		neev = int64(data[(y-1)*w+x+2])
	} else {
		neev = nev
	}
	if x > 1 {
		wwv = int64(data[y*w+x-2])
	} else {
		wwv = wv
	}
	return
}

// modPredict 按指定预测器编号计算Modular当前像素的预测值
// 入参: pred 预测器编号, wv 左邻像素, nv 上邻像素, nwv 左上邻像素, nev 右上邻像素, nnv 上两行像素, neev 右上两列像素, wwv 左两列像素, wpPred 放大8倍的加权预测值
// 返回: int64 计算得到的像素预测值
func modPredict(pred uint8, wv, nv, nwv, nev, nnv, neev, wwv, wpPred int64) int64 {
	switch pred {
	case 0:
		return 0
	case 1:
		return wv
	case 2:
		return nv
	case 3:
		return (wv + nv) / 2
	case 4:
		if abs64(nv-nwv) < abs64(wv-nwv) {
			return wv
		}
		return nv
	case 5:
		return clamp64(wv+nv-nwv, min(wv, nv), max(wv, nv))
	case 6:
		return (wpPred + 3) >> 3
	case 7:
		return nev
	case 8:
		return nwv
	case 9:
		return wwv
	case 10:
		return (wv + nwv) / 2
	case 11:
		return (nv + nwv) / 2
	case 12:
		return (nv + nev) / 2
	case 13:
		return (6*nv - 2*nnv + 7*wv + wwv + neev + 3*nev + 8) / 16
	default:
		return 0
	}
}

// filterMATree 依据单通道恒定的通道索引与子流索引静态裁剪MA决策树并精算可达子树的属性与预测器掩码
// 入参: nodes 原始MA决策树节点切片, chIdx 当前通道索引, streamIdx 当前子流索引
// 返回: []maNode 裁剪后的局部子树节点切片, bool 是否使用WP, bool 是否引用前序通道, int32 最大属性编号, uint32 低16位属性使用掩码, uint16 预测器使用掩码
func filterMATree(nodes []maNode, chIdx, streamIdx int32) ([]maNode, bool, bool, int32, uint32, uint16) {
	if len(nodes) == 0 {
		return nil, false, false, -1, 0, 0
	}
	var out []maNode
	var usesWP bool
	var usesPrevRefs bool
	var propMask uint32
	var predMask uint16
	maxProp := int32(-1)
	var build func(idx uint32) uint32
	build = func(idx uint32) uint32 {
		for int(idx) < len(nodes) {
			n := nodes[idx]
			if n.property < 0 {
				predMask |= 1 << uint(n.predictor)
				if n.predictor == 6 {
					usesWP = true
				}
				id := uint32(len(out))
				out = append(out, n)
				return id
			}
			if n.property == 0 {
				if chIdx > n.value {
					idx = n.left
				} else {
					idx = n.right
				}
				continue
			}
			if n.property == 1 {
				if streamIdx > n.value {
					idx = n.left
				} else {
					idx = n.right
				}
				continue
			}
			if n.property < 16 {
				propMask |= 1 << uint(n.property)
			} else {
				usesPrevRefs = true
			}
			if n.property == 15 {
				usesWP = true
			}
			if n.property > maxProp {
				maxProp = n.property
			}
			id := uint32(len(out))
			out = append(out, n)
			leftID := build(n.left)
			rightID := build(n.right)
			out[id].left = leftID
			out[id].right = rightID
			return id
		}
		return 0
	}
	build(0)
	return out, usesWP, usesPrevRefs, maxProp, propMask, predMask
}

// buildPrevRefPlans 根据局部MA子树节点静态提取实际被引用的前序参考通道及其梯度计算需求
// 入参: mi Modular图像, chIdx 当前通道索引, nodes 局部MA子树节点切片
// 返回: []prevRefPlan 静态裁剪后的前序参考通道计划列表
func buildPrevRefPlans(mi *modularImage, chIdx int, nodes []maNode) []prevRefPlan {
	ch := &mi.channels[chIdx]
	w, h := ch.w, ch.h
	minRef := mi.nbMetaChannels
	if chIdx < mi.nbMetaChannels {
		minRef = 0
	}
	var refs []int
	for j := chIdx - 1; j >= minRef; j-- {
		pj := &mi.channels[j]
		if pj.decoded && len(pj.data) >= w*h && pj.w == w && pj.h == h && pj.hshift == ch.hshift && pj.vshift == ch.vshift {
			refs = append(refs, j)
		}
	}
	if len(refs) == 0 {
		return nil
	}
	needFlags := make([]uint8, len(refs))
	for _, nd := range nodes {
		if nd.property >= 16 {
			rel := int(nd.property) - 16
			rIdx := rel >> 2
			if rIdx < len(refs) {
				if rel&3 < 2 {
					needFlags[rIdx] |= 1
				} else {
					needFlags[rIdx] |= 2
				}
			}
		}
	}
	var plans []prevRefPlan
	for rIdx, j := range refs {
		f := needFlags[rIdx]
		if f == 0 {
			continue
		}
		plans = append(plans, prevRefPlan{
			data:     mi.channels[j].data,
			propBase: 16 + rIdx*4,
			needVal:  (f & 1) != 0,
			needGrad: (f & 2) != 0,
		})
	}
	return plans
}

// decodeModularSingleLeaf 使用寄存器化熵解码与按行拆段零边界分支快速解码单叶非WP Modular通道
// 入参: br 源位读取器, ed 熵解码器, data 目标通道像素切片, w 通道宽度, h 通道高度, ln 唯一叶节点
// 返回: error 熵解码错误
func decodeModularSingleLeaf(br *bitReader, ed *entropyDecoder, data []int32, w, h int, ln maNode) error {
	var fr entropyFastReader
	if err := fr.initWithHint(ed, br, w*h); err != nil {
		return err
	}
	defer fr.sync()
	pred := ln.predictor
	ctx := int(ln.ctx)
	mul := int64(ln.multiplier)
	off := int64(ln.offset)
	mode := 0
	if ed.usePrefix {
		mode |= 2
	}
	if ed.lz77.enabled {
		mode |= 1
	}
	if pred == 0 {
		n := w * h
		switch mode {
		case 0:
			cl := fr.clusters[ctx]
			cfg := fr.configs[cl]
			tabBase := uint32(cl) << ansLogTabSize
			ansTable := fr.ansTable
			state := fr.state
			buf := fr.buf
			nbits := fr.bits
			dataBytes := fr.data
			bytePos := fr.bytePos
			dataLimit := len(dataBytes) - 4
			if fr.overrun != 0 {
				dataLimit = -1
			}
			if n > 0 {
				_ = data[n-1]
			}
			for i := range n {
				e := ansTable[tabBase|(state&ansTabMask)]
				tok := e & 0xff
				state = ((e>>20)+1)*(state>>ansLogTabSize) + ((e >> 8) & ansTabMask)
				if state < (1 << 16) {
					if nbits < 16 {
						if bytePos <= dataLimit {
							buf |= uint64(binary.LittleEndian.Uint32(dataBytes[bytePos:])) << uint(nbits)
							bytePos += 4
							nbits += 32
						} else {
							fr.bytePos, fr.buf, fr.bits = bytePos, buf, nbits
							fr.refill()
							bytePos, buf, nbits = fr.bytePos, fr.buf, fr.bits
							if nbits < 16 {
								fr.state = state
								return fr.failEOF(16)
							}
						}
					}
					state = (state << 16) | uint32(buf&0xffff)
					buf >>= 16
					nbits -= 16
				}
				var u uint32
				if tok < cfg.split {
					u = tok
				} else {
					fr.state, fr.bytePos, fr.buf, fr.bits = state, bytePos, buf, nbits
					var uerr error
					u, uerr = fr.readHybridFast(cfg, tok)
					if uerr != nil {
						return uerr
					}
					bytePos, buf, nbits = fr.bytePos, fr.buf, fr.bits
				}
				data[i] = int32(int64(unpackSigned(u))*mul + off)
			}
			fr.state, fr.bytePos, fr.buf, fr.bits = state, bytePos, buf, nbits
		case 1:
			var batch [64]uint32
			for i := 0; i < n; {
				if fr.lzNumToCopy >= 8 {
					cnt := fr.copyLZ77Batch(batch[:min(len(batch), n-i)])
					dst := data[i : i+cnt]
					for k := range cnt {
						dst[k] = int32(int64(unpackSigned(batch[k]))*mul + off)
					}
					i += cnt
					continue
				}
				u, err := fr.readUintANSLZ(ctx)
				if err != nil {
					return err
				}
				data[i] = int32(int64(unpackSigned(u))*mul + off)
				i++
			}
		case 2:
			cl := fr.clusters[ctx]
			cfg := fr.configs[cl]
			ht := &fr.huff[cl]
			root := &ht.root
			buf := fr.buf
			nbits := fr.bits
			if n > 0 {
				_ = data[n-1]
			}
			for i := range n {
				if nbits < 15 {
					fr.buf, fr.bits = buf, nbits
					fr.refill()
					buf, nbits = fr.buf, fr.bits
				}
				v := uint32(buf) & huffRootMask
				e := root[v]
				var tok uint32
				if e.bits != 0xff {
					b := int(e.bits)
					if nbits < b {
						fr.buf, fr.bits = buf, nbits
						return fr.failEOF(b)
					}
					buf >>= uint(b)
					nbits -= b
					tok = uint32(e.sym)
				} else {
					fr.buf, fr.bits = buf, nbits
					var perr error
					tok, perr = fr.readPrefixSlow(ht, v)
					if perr != nil {
						return perr
					}
					buf, nbits = fr.buf, fr.bits
				}
				var u uint32
				if tok < cfg.split {
					u = tok
				} else {
					fr.buf, fr.bits = buf, nbits
					var uerr error
					u, uerr = fr.readHybridFast(cfg, tok)
					if uerr != nil {
						return uerr
					}
					buf, nbits = fr.buf, fr.bits
				}
				data[i] = int32(int64(unpackSigned(u))*mul + off)
			}
			fr.buf, fr.bits = buf, nbits
		default:
			var batch [64]uint32
			for i := 0; i < n; {
				if fr.lzNumToCopy >= 8 {
					cnt := fr.copyLZ77Batch(batch[:min(len(batch), n-i)])
					dst := data[i : i+cnt]
					for k := range cnt {
						dst[k] = int32(int64(unpackSigned(batch[k]))*mul + off)
					}
					i += cnt
					continue
				}
				u, err := fr.readUintPrefixLZ(ctx)
				if err != nil {
					return err
				}
				data[i] = int32(int64(unpackSigned(u))*mul + off)
				i++
			}
		}
		return nil
	}
	if mode == 0 && (pred == 1 || pred == 2 || pred == 5) {
		if w <= 0 || h <= 0 {
			return nil
		}
		cl := fr.clusters[ctx]
		cfg := fr.configs[cl]
		tabBase := uint32(cl) << ansLogTabSize
		ansTable := fr.ansTable
		state := fr.state
		buf := fr.buf
		nbits := fr.bits
		dataBytes := fr.data
		bytePos := fr.bytePos
		dataLimit := len(dataBytes) - 4
		if fr.overrun != 0 {
			dataLimit = -1
		}
		split := cfg.split
		if pred == 1 {
			for y := range h {
				rowOff := y * w
				curRow := data[rowOff : rowOff+w]
				_ = curRow[w-1]
				var wv int64
				if y > 0 {
					wv = int64(data[rowOff-w])
				}
				for x := range w {
					e := ansTable[tabBase|(state&ansTabMask)]
					tok := e & 0xff
					state = ((e>>20)+1)*(state>>ansLogTabSize) + ((e >> 8) & ansTabMask)
					if state < (1 << 16) {
						if nbits < 16 {
							if bytePos <= dataLimit {
								buf |= uint64(binary.LittleEndian.Uint32(dataBytes[bytePos:])) << uint(nbits)
								bytePos += 4
								nbits += 32
							} else {
								fr.bytePos, fr.buf, fr.bits = bytePos, buf, nbits
								fr.refill()
								bytePos, buf, nbits = fr.bytePos, fr.buf, fr.bits
								if nbits < 16 {
									fr.state = state
									return fr.failEOF(16)
								}
							}
						}
						state = (state << 16) | uint32(buf&0xffff)
						buf >>= 16
						nbits -= 16
					}
					u := tok
					if tok >= split {
						fr.state, fr.bytePos, fr.buf, fr.bits = state, bytePos, buf, nbits
						var uerr error
						u, uerr = fr.readHybridFast(cfg, tok)
						if uerr != nil {
							return uerr
						}
						bytePos, buf, nbits = fr.bytePos, fr.buf, fr.bits
					}
					v := int32(int64(int32((u>>1)^-(u&1)))*mul + off + wv)
					curRow[x] = v
					wv = int64(v)
				}
			}
			fr.state, fr.bytePos, fr.buf, fr.bits = state, bytePos, buf, nbits
			return nil
		}
		if pred == 2 {
			firstRow := data[:w]
			_ = firstRow[w-1]
			var wv int64
			for x := range w {
				e := ansTable[tabBase|(state&ansTabMask)]
				tok := e & 0xff
				state = ((e>>20)+1)*(state>>ansLogTabSize) + ((e >> 8) & ansTabMask)
				if state < (1 << 16) {
					if nbits < 16 {
						if bytePos <= dataLimit {
							buf |= uint64(binary.LittleEndian.Uint32(dataBytes[bytePos:])) << uint(nbits)
							bytePos += 4
							nbits += 32
						} else {
							fr.bytePos, fr.buf, fr.bits = bytePos, buf, nbits
							fr.refill()
							bytePos, buf, nbits = fr.bytePos, fr.buf, fr.bits
							if nbits < 16 {
								fr.state = state
								return fr.failEOF(16)
							}
						}
					}
					state = (state << 16) | uint32(buf&0xffff)
					buf >>= 16
					nbits -= 16
				}
				u := tok
				if tok >= split {
					fr.state, fr.bytePos, fr.buf, fr.bits = state, bytePos, buf, nbits
					var uerr error
					u, uerr = fr.readHybridFast(cfg, tok)
					if uerr != nil {
						return uerr
					}
					bytePos, buf, nbits = fr.bytePos, fr.buf, fr.bits
				}
				v := int32(int64(int32((u>>1)^-(u&1)))*mul + off + wv)
				firstRow[x] = v
				wv = int64(v)
			}
			for y := 1; y < h; y++ {
				rowOff := y * w
				curRow := data[rowOff : rowOff+w]
				prevRow := data[rowOff-w : rowOff]
				_ = curRow[w-1]
				_ = prevRow[w-1]
				for x := range w {
					e := ansTable[tabBase|(state&ansTabMask)]
					tok := e & 0xff
					state = ((e>>20)+1)*(state>>ansLogTabSize) + ((e >> 8) & ansTabMask)
					if state < (1 << 16) {
						if nbits < 16 {
							if bytePos <= dataLimit {
								buf |= uint64(binary.LittleEndian.Uint32(dataBytes[bytePos:])) << uint(nbits)
								bytePos += 4
								nbits += 32
							} else {
								fr.bytePos, fr.buf, fr.bits = bytePos, buf, nbits
								fr.refill()
								bytePos, buf, nbits = fr.bytePos, fr.buf, fr.bits
								if nbits < 16 {
									fr.state = state
									return fr.failEOF(16)
								}
							}
						}
						state = (state << 16) | uint32(buf&0xffff)
						buf >>= 16
						nbits -= 16
					}
					u := tok
					if tok >= split {
						fr.state, fr.bytePos, fr.buf, fr.bits = state, bytePos, buf, nbits
						var uerr error
						u, uerr = fr.readHybridFast(cfg, tok)
						if uerr != nil {
							return uerr
						}
						bytePos, buf, nbits = fr.bytePos, fr.buf, fr.bits
					}
					curRow[x] = int32(int64(int32((u>>1)^-(u&1)))*mul + off + int64(prevRow[x]))
				}
			}
			fr.state, fr.bytePos, fr.buf, fr.bits = state, bytePos, buf, nbits
			return nil
		}
		firstRow := data[:w]
		_ = firstRow[w-1]
		var wv0 int64
		for x := range w {
			e := ansTable[tabBase|(state&ansTabMask)]
			tok := e & 0xff
			state = ((e>>20)+1)*(state>>ansLogTabSize) + ((e >> 8) & ansTabMask)
			if state < (1 << 16) {
				if nbits < 16 {
					if bytePos <= dataLimit {
						buf |= uint64(binary.LittleEndian.Uint32(dataBytes[bytePos:])) << uint(nbits)
						bytePos += 4
						nbits += 32
					} else {
						fr.bytePos, fr.buf, fr.bits = bytePos, buf, nbits
						fr.refill()
						bytePos, buf, nbits = fr.bytePos, fr.buf, fr.bits
						if nbits < 16 {
							fr.state = state
							return fr.failEOF(16)
						}
					}
				}
				state = (state << 16) | uint32(buf&0xffff)
				buf >>= 16
				nbits -= 16
			}
			u := tok
			if tok >= split {
				fr.state, fr.bytePos, fr.buf, fr.bits = state, bytePos, buf, nbits
				var uerr error
				u, uerr = fr.readHybridFast(cfg, tok)
				if uerr != nil {
					return uerr
				}
				bytePos, buf, nbits = fr.bytePos, fr.buf, fr.bits
			}
			v := int32(int64(int32((u>>1)^-(u&1)))*mul + off + wv0)
			firstRow[x] = v
			wv0 = int64(v)
		}
		for y := 1; y < h; y++ {
			rowOff := y * w
			curRow := data[rowOff : rowOff+w]
			prevRow := data[rowOff-w : rowOff]
			_ = curRow[w-1]
			_ = prevRow[w-1]
			e0 := ansTable[tabBase|(state&ansTabMask)]
			tok0 := e0 & 0xff
			state = ((e0>>20)+1)*(state>>ansLogTabSize) + ((e0 >> 8) & ansTabMask)
			if state < (1 << 16) {
				if nbits < 16 {
					if bytePos <= dataLimit {
						buf |= uint64(binary.LittleEndian.Uint32(dataBytes[bytePos:])) << uint(nbits)
						bytePos += 4
						nbits += 32
					} else {
						fr.bytePos, fr.buf, fr.bits = bytePos, buf, nbits
						fr.refill()
						bytePos, buf, nbits = fr.bytePos, fr.buf, fr.bits
						if nbits < 16 {
							fr.state = state
							return fr.failEOF(16)
						}
					}
				}
				state = (state << 16) | uint32(buf&0xffff)
				buf >>= 16
				nbits -= 16
			}
			u0 := tok0
			if tok0 >= split {
				fr.state, fr.bytePos, fr.buf, fr.bits = state, bytePos, buf, nbits
				var uerr error
				u0, uerr = fr.readHybridFast(cfg, tok0)
				if uerr != nil {
					return uerr
				}
				bytePos, buf, nbits = fr.bytePos, fr.buf, fr.bits
			}
			nv := int64(prevRow[0])
			wv := int64(int32(int64(int32((u0>>1)^-(u0&1)))*mul + off + nv))
			curRow[0] = int32(wv)
			nwv := nv
			for x := 1; x < w; x++ {
				e := ansTable[tabBase|(state&ansTabMask)]
				tok := e & 0xff
				state = ((e>>20)+1)*(state>>ansLogTabSize) + ((e >> 8) & ansTabMask)
				if state < (1 << 16) {
					if nbits < 16 {
						if bytePos <= dataLimit {
							buf |= uint64(binary.LittleEndian.Uint32(dataBytes[bytePos:])) << uint(nbits)
							bytePos += 4
							nbits += 32
						} else {
							fr.bytePos, fr.buf, fr.bits = bytePos, buf, nbits
							fr.refill()
							bytePos, buf, nbits = fr.bytePos, fr.buf, fr.bits
							if nbits < 16 {
								fr.state = state
								return fr.failEOF(16)
							}
						}
					}
					state = (state << 16) | uint32(buf&0xffff)
					buf >>= 16
					nbits -= 16
				}
				u := tok
				if tok >= split {
					fr.state, fr.bytePos, fr.buf, fr.bits = state, bytePos, buf, nbits
					var uerr error
					u, uerr = fr.readHybridFast(cfg, tok)
					if uerr != nil {
						return uerr
					}
					bytePos, buf, nbits = fr.bytePos, fr.buf, fr.bits
				}
				nv = int64(prevRow[x])
				lo, hi := wv, nv
				if lo > hi {
					lo, hi = hi, lo
				}
				p := wv + nv - nwv
				if p < lo {
					p = lo
				} else if p > hi {
					p = hi
				}
				v := int32(int64(int32((u>>1)^-(u&1)))*mul + off + p)
				curRow[x] = v
				wv = int64(v)
				nwv = nv
			}
		}
		fr.state, fr.bytePos, fr.buf, fr.bits = state, bytePos, buf, nbits
		return nil
	}
	readU := fr.readUintANSNoLZ
	switch mode {
	case 1:
		readU = fr.readUintANSLZ
	case 2:
		readU = fr.readUintPrefixNoLZ
	case 3:
		readU = fr.readUintPrefixLZ
	}
	if pred == 1 {
		var batch [64]uint32
		hasLZ := (mode & 1) != 0
		for y := range h {
			rowOff := y * w
			curRow := data[rowOff : rowOff+w]
			var wv int64
			if y > 0 {
				wv = int64(data[rowOff-w])
			}
			for x := 0; x < w; {
				if hasLZ && fr.lzNumToCopy >= 8 {
					cnt := fr.copyLZ77Batch(batch[:min(len(batch), w-x)])
					dst := curRow[x : x+cnt]
					for k := range cnt {
						v := int32(int64(unpackSigned(batch[k]))*mul + off + wv)
						dst[k] = v
						wv = int64(v)
					}
					x += cnt
					continue
				}
				u, err := readU(ctx)
				if err != nil {
					return err
				}
				v := int32(int64(unpackSigned(u))*mul + off + wv)
				curRow[x] = v
				wv = int64(v)
				x++
			}
		}
		return nil
	}
	if pred == 2 {
		u0, err := readU(ctx)
		if err != nil {
			return err
		}
		wv := int64(int32(int64(unpackSigned(u0))*mul + off))
		data[0] = int32(wv)
		for x := 1; x < w; x++ {
			u, err := readU(ctx)
			if err != nil {
				return err
			}
			v := int32(int64(unpackSigned(u))*mul + off + wv)
			data[x] = v
			wv = int64(v)
		}
		for y := 1; y < h; y++ {
			rowOff := y * w
			curRow := data[rowOff : rowOff+w]
			prevRow := data[rowOff-w : rowOff]
			for x := range w {
				u, err := readU(ctx)
				if err != nil {
					return err
				}
				curRow[x] = int32(int64(unpackSigned(u))*mul + off + int64(prevRow[x]))
			}
		}
		return nil
	}
	if pred == 5 {
		for y := range h {
			rowOff := y * w
			curRow := data[rowOff : rowOff+w]
			if y == 0 {
				var wv int64
				for x := range w {
					u, err := readU(ctx)
					if err != nil {
						return err
					}
					v := int32(int64(unpackSigned(u))*mul + off + wv)
					curRow[x] = v
					wv = int64(v)
				}
				continue
			}
			prevRow := data[rowOff-w : rowOff]
			u0, err := readU(ctx)
			if err != nil {
				return err
			}
			nv := int64(prevRow[0])
			wv := int64(int32(int64(unpackSigned(u0))*mul + off + nv))
			curRow[0] = int32(wv)
			nwv := nv
			for x := 1; x < w; x++ {
				u, err := readU(ctx)
				if err != nil {
					return err
				}
				nv = int64(prevRow[x])
				p := clamp64(wv+nv-nwv, min(wv, nv), max(wv, nv))
				v := int32(int64(unpackSigned(u))*mul + off + p)
				curRow[x] = v
				wv = int64(v)
				nwv = nv
			}
		}
		return nil
	}
	for y := range h {
		rowOff := y * w
		curRow := data[rowOff : rowOff+w]
		if y >= 2 && w >= 5 {
			prevRow := data[rowOff-w : rowOff]
			prev2Row := data[rowOff-2*w : rowOff-w]
			for x := range 2 {
				u, err := readU(ctx)
				if err != nil {
					return err
				}
				wv, nv, nwv, nev, nnv, neev, wwv := modNeighbors(data, w, x, y)
				curRow[x] = int32(int64(unpackSigned(u))*mul + off + modPredict(pred, wv, nv, nwv, nev, nnv, neev, wwv, 0))
			}
			for x := 2; x < w-2; x++ {
				u, err := readU(ctx)
				if err != nil {
					return err
				}
				wv := int64(curRow[x-1])
				wwv := int64(curRow[x-2])
				nv := int64(prevRow[x])
				nwv := int64(prevRow[x-1])
				nev := int64(prevRow[x+1])
				neev := int64(prevRow[x+2])
				nnv := int64(prev2Row[x])
				curRow[x] = int32(int64(unpackSigned(u))*mul + off + modPredict(pred, wv, nv, nwv, nev, nnv, neev, wwv, 0))
			}
			for x := w - 2; x < w; x++ {
				u, err := readU(ctx)
				if err != nil {
					return err
				}
				wv, nv, nwv, nev, nnv, neev, wwv := modNeighbors(data, w, x, y)
				curRow[x] = int32(int64(unpackSigned(u))*mul + off + modPredict(pred, wv, nv, nwv, nev, nnv, neev, wwv, 0))
			}
			continue
		}
		for x := range w {
			u, err := readU(ctx)
			if err != nil {
				return err
			}
			wv, nv, nwv, nev, nnv, neev, wwv := modNeighbors(data, w, x, y)
			curRow[x] = int32(int64(unpackSigned(u))*mul + off + modPredict(pred, wv, nv, nwv, nev, nnv, neev, wwv, 0))
		}
	}
	return nil
}

// decodeModularPixelSlow 解码单个边界或含前序参考通道的Modular像素并同步更新WP状态与前序属性
// 入参: data 通道像素切片, w 通道宽度, x 像素横坐标, y 像素纵坐标, rowOff 当前行起始偏移, wv 左邻样本, nv 上邻样本, nwv 左上样本, nev 右上样本, nnv 上两行样本, neev 右上两列样本, wwv 左两列样本, inner 是否处于安全内区, nodes 局部MA子树, prevPlans 前序参考通道计划, props 属性数组, wst 加权预测器状态, fr 寄存器化熵读取器, propMask 属性掩码, mode 熵解码特化模式, prevProp9 上一像素属性9指针
// 返回: error 熵解码错误
func decodeModularPixelSlow(data []int32, w, x, y, rowOff int, wv, nv, nwv, nev, nnv, neev, wwv int64, inner bool, nodes []maNode, prevPlans []prevRefPlan, props []int32, wst *wpState, fr *entropyFastReader, propMask uint32, mode int, prevProp9 *int64) error {
	if (propMask & (1 << 3)) != 0 {
		props[3] = int32(x)
	}
	var wpPred int64
	var maxErr int32
	if wst != nil {
		if inner {
			wpPred, maxErr = wst.predictInner(x, wv, nv, nwv, nev, nnv)
		} else {
			wpPred, maxErr = wst.predict(x, y, wv, nv, nwv, nev, nnv)
		}
		if (propMask & (1 << 15)) != 0 {
			props[15] = maxErr
		}
	}
	if (propMask & (1 << 4)) != 0 {
		props[4] = absInt32Safe(nv)
	}
	if (propMask & (1 << 5)) != 0 {
		props[5] = absInt32Safe(wv)
	}
	if (propMask & (1 << 6)) != 0 {
		props[6] = int32(nv)
	}
	if (propMask & (1 << 7)) != 0 {
		props[7] = int32(wv)
	}
	if (propMask & ((1 << 8) | (1 << 9))) != 0 {
		curProp9 := wv + nv - nwv
		if (propMask & (1 << 8)) != 0 {
			if x > 0 {
				props[8] = int32(wv - *prevProp9)
			} else {
				props[8] = int32(wv)
			}
		}
		if (propMask & (1 << 9)) != 0 {
			props[9] = int32(curProp9)
		}
		*prevProp9 = curProp9
	}
	if (propMask & (1 << 10)) != 0 {
		props[10] = int32(wv - nwv)
	}
	if (propMask & (1 << 11)) != 0 {
		props[11] = int32(nwv - nv)
	}
	if (propMask & (1 << 12)) != 0 {
		props[12] = int32(nv - nev)
	}
	if (propMask & (1 << 13)) != 0 {
		props[13] = int32(nv - nnv)
	}
	if (propMask & (1 << 14)) != 0 {
		props[14] = int32(wv - wwv)
	}
	if len(prevPlans) > 0 {
		pos := rowOff + x
		if inner {
			prevPos := pos - w
			for i := range prevPlans {
				pr := &prevPlans[i]
				pd := pr.data
				rC := int64(pd[pos])
				k := pr.propBase
				if pr.needVal {
					props[k] = absInt32Safe(rC)
					props[k+1] = int32(rC)
				}
				if pr.needGrad {
					rW := int64(pd[pos-1])
					rN := int64(pd[prevPos])
					rNW := int64(pd[prevPos-1])
					rG := clamp64(rW+rN-rNW, min(rW, rN), max(rW, rN))
					props[k+2] = absInt32Safe(rC - rG)
					props[k+3] = int32(rC - rG)
				}
			}
		} else {
			for i := range prevPlans {
				pr := &prevPlans[i]
				pd := pr.data
				rC := int64(pd[pos])
				k := pr.propBase
				if pr.needVal {
					props[k] = absInt32Safe(rC)
					props[k+1] = int32(rC)
				}
				if pr.needGrad {
					var rW, rN, rNW int64
					if x > 0 {
						rW = int64(pd[pos-1])
					}
					if y > 0 {
						rN = int64(pd[pos-w])
					} else {
						rN = rW
					}
					if x > 0 && y > 0 {
						rNW = int64(pd[pos-w-1])
					} else {
						rNW = rW
					}
					rG := clamp64(rW+rN-rNW, min(rW, rN), max(rW, rN))
					props[k+2] = absInt32Safe(rC - rG)
					props[k+3] = int32(rC - rG)
				}
			}
		}
	}
	idx := uint32(0)
	for nodes[idx].property >= 0 {
		nd := &nodes[idx]
		if props[nd.property] > nd.value {
			idx = nd.left
		} else {
			idx = nd.right
		}
	}
	ln := &nodes[idx]
	var u uint32
	var err error
	switch mode {
	case 0:
		u, err = fr.readUintANSNoLZ(int(ln.ctx))
	case 1:
		u, err = fr.readUintANSLZ(int(ln.ctx))
	case 2:
		u, err = fr.readUintPrefixNoLZ(int(ln.ctx))
	default:
		u, err = fr.readUintPrefixLZ(int(ln.ctx))
	}
	if err != nil {
		return err
	}
	diff := int64(unpackSigned(u))*int64(ln.multiplier) + int64(ln.offset)
	predVal := modPredict(ln.predictor, wv, nv, nwv, nev, nnv, neev, wwv, wpPred)
	val := int32(diff + predVal)
	data[rowOff+x] = val
	if wst != nil {
		wst.update(x, int64(val))
	}
	return nil
}

// decodeModularInnerWPRow 无闭包零边界分支解码启用WP且无前序参考通道的内区扫描行，按需计算MA属性并对rANS模式寄存器化
// 入参: curRow 当前行切片, prevRow 上一行切片, prev2Row 上两行切片, xStart 内区起始横坐标, xEnd 内区结束横坐标, nodes 局部MA子树, props 属性数组, wst 加权预测器状态, fr 寄存器化熵读取器, propMask 属性掩码, mode 熵解码特化模式, needNEE 是否需读取右上两列, needWW 是否需读取左两列, prevProp9 上一像素属性9初值
// 返回: int64 行尾更新后的属性9值, error 熵解码错误
func decodeModularInnerWPRow(curRow, prevRow, prev2Row []int32, xStart, xEnd int, nodes []maNode, props []int32, wst *wpState, fr *entropyFastReader, propMask uint32, mode int, needNEE, needWW bool, prevProp9 int64) (int64, error) {
	if xStart >= xEnd {
		return prevProp9, nil
	}
	_ = curRow[xEnd-1]
	_ = prevRow[xEnd]
	_ = prev2Row[xEnd-1]
	wpCur := wst.rows[wst.curOff:]
	wpPrev := wst.rows[wst.prevOff:]
	_ = wpCur[xEnd+1]
	_ = wpPrev[xEnd+2]
	prop2 := props[2]
	needProp8 := (propMask & (1 << 8)) != 0
	needProp9 := (propMask & (1 << 9)) != 0
	needProp15 := (propMask & (1 << 15)) != 0
	if mode == 0 {
		state := fr.state
		buf := fr.buf
		nbits := fr.bits
		dataBytes := fr.data
		bytePos := fr.bytePos
		dataLimit := len(dataBytes) - 4
		if fr.overrun != 0 {
			dataLimit = -1
		}
		clusters := fr.clusters
		configs := fr.configs
		ansTable := fr.ansTable
		if len(nodes) == 1 && nodes[0].property < 0 {
			ln := nodes[0]
			cl := clusters[ln.ctx]
			cfg := configs[cl]
			tabBase := uint32(cl) << ansLogTabSize
			mul := int64(ln.multiplier)
			off := int64(ln.offset)
			pred := ln.predictor
			for x := xStart; x < xEnd; x++ {
				wv := int64(curRow[x-1])
				nv := int64(prevRow[x])
				nwv := int64(prevRow[x-1])
				nev := int64(prevRow[x+1])
				nnv := int64(prev2Row[x])
				var neev, wwv int64
				if needNEE {
					neev = int64(prevRow[x+2])
				}
				if needWW {
					wwv = int64(curRow[x-2])
				}
				xi := x + 2
				wpPred, _ := wst.wpPredictInnerFast(xi, wv, nv, nwv, nev, nnv, false)
				e := ansTable[tabBase|(state&ansTabMask)]
				tok := e & 0xff
				state = ((e>>20)+1)*(state>>ansLogTabSize) + ((e >> 8) & ansTabMask)
				if state < (1 << 16) {
					if nbits < 16 {
						if bytePos <= dataLimit {
							buf |= uint64(binary.LittleEndian.Uint32(dataBytes[bytePos:])) << uint(nbits)
							bytePos += 4
							nbits += 32
						} else {
							fr.bytePos, fr.buf, fr.bits = bytePos, buf, nbits
							fr.refill()
							bytePos, buf, nbits = fr.bytePos, fr.buf, fr.bits
							if nbits < 16 {
								fr.state = state
								return prevProp9, fr.failEOF(16)
							}
						}
					}
					state = (state << 16) | uint32(buf&0xffff)
					buf >>= 16
					nbits -= 16
				}
				var u uint32
				if tok < cfg.split {
					u = tok
				} else {
					fr.state, fr.bytePos, fr.buf, fr.bits = state, bytePos, buf, nbits
					var uerr error
					u, uerr = fr.readHybridFast(cfg, tok)
					if uerr != nil {
						return prevProp9, uerr
					}
					bytePos, buf, nbits = fr.bytePos, fr.buf, fr.bits
				}
				diff := int64(unpackSigned(u))*mul + off
				var predVal int64
				if pred == 6 {
					predVal = (wpPred + 3) >> 3
				} else if pred == 5 {
					predVal = clamp64(wv+nv-nwv, min(wv, nv), max(wv, nv))
				} else {
					predVal = modPredict(pred, wv, nv, nwv, nev, nnv, neev, wwv, wpPred)
				}
				val := int32(diff + predVal)
				curRow[x] = val
				v3 := int64(val) << 3
				dst := &wpCur[xi]
				dst.err = int32(wpPred - v3)
				d0 := wst.lastSub[0] - v3
				m0 := d0 >> 63
				dst.sub[0] = uint32(((d0 ^ m0) - m0 + 3) >> 3)
				d1 := wst.lastSub[1] - v3
				m1 := d1 >> 63
				dst.sub[1] = uint32(((d1 ^ m1) - m1 + 3) >> 3)
				d2 := wst.lastSub[2] - v3
				m2 := d2 >> 63
				dst.sub[2] = uint32(((d2 ^ m2) - m2 + 3) >> 3)
				d3 := wst.lastSub[3] - v3
				m3 := d3 >> 63
				dst.sub[3] = uint32(((d3 ^ m3) - m3 + 3) >> 3)
			}
			fr.state, fr.bytePos, fr.buf, fr.bits = state, bytePos, buf, nbits
			return prevProp9, nil
		}
		for x := xStart; x < xEnd; x++ {
			wv := int64(curRow[x-1])
			nv := int64(prevRow[x])
			nwv := int64(prevRow[x-1])
			nev := int64(prevRow[x+1])
			nnv := int64(prev2Row[x])
			var neev, wwv int64
			if needNEE {
				neev = int64(prevRow[x+2])
			}
			if needWW {
				wwv = int64(curRow[x-2])
			}
			xi := x + 2
			wpPred, maxErr := wst.wpPredictInnerFast(xi, wv, nv, nwv, nev, nnv, needProp15)
			var p8 int32
			if needProp8 {
				curP9 := wv + nv - nwv
				p8 = int32(wv - prevProp9)
				prevProp9 = curP9
			}
			idx := uint32(0)
			for {
				nd := &nodes[idx]
				p := nd.property
				if p < 0 {
					break
				}
				var pv int32
				switch p {
				case 2:
					pv = prop2
				case 3:
					pv = int32(x)
				case 4:
					pv = absInt32Safe(nv)
				case 5:
					pv = absInt32Safe(wv)
				case 6:
					pv = int32(nv)
				case 7:
					pv = int32(wv)
				case 8:
					pv = p8
				case 9:
					pv = int32(wv + nv - nwv)
				case 10:
					pv = int32(wv - nwv)
				case 11:
					pv = int32(nwv - nv)
				case 12:
					pv = int32(nv - nev)
				case 13:
					pv = int32(nv - nnv)
				case 14:
					pv = int32(wv - wwv)
				case 15:
					pv = maxErr
				default:
					pv = props[p]
				}
				if pv > nd.value {
					idx = nd.left
				} else {
					idx = nd.right
				}
			}
			ln := &nodes[idx]
			cl := clusters[ln.ctx]
			e := ansTable[(uint32(cl)<<ansLogTabSize)|(state&ansTabMask)]
			tok := e & 0xff
			state = ((e>>20)+1)*(state>>ansLogTabSize) + ((e >> 8) & ansTabMask)
			if state < (1 << 16) {
				if nbits < 16 {
					if bytePos <= dataLimit {
						buf |= uint64(binary.LittleEndian.Uint32(dataBytes[bytePos:])) << uint(nbits)
						bytePos += 4
						nbits += 32
					} else {
						fr.bytePos, fr.buf, fr.bits = bytePos, buf, nbits
						fr.refill()
						bytePos, buf, nbits = fr.bytePos, fr.buf, fr.bits
						if nbits < 16 {
							fr.state = state
							return prevProp9, fr.failEOF(16)
						}
					}
				}
				state = (state << 16) | uint32(buf&0xffff)
				buf >>= 16
				nbits -= 16
			}
			cfg := configs[cl]
			var u uint32
			if tok < cfg.split {
				u = tok
			} else {
				fr.state, fr.bytePos, fr.buf, fr.bits = state, bytePos, buf, nbits
				var uerr error
				u, uerr = fr.readHybridFast(cfg, tok)
				if uerr != nil {
					return prevProp9, uerr
				}
				bytePos, buf, nbits = fr.bytePos, fr.buf, fr.bits
			}
			diff := int64(unpackSigned(u))*int64(ln.multiplier) + int64(ln.offset)
			var predVal int64
			if ln.predictor == 6 {
				predVal = (wpPred + 3) >> 3
			} else if ln.predictor == 5 {
				predVal = clamp64(wv+nv-nwv, min(wv, nv), max(wv, nv))
			} else {
				predVal = modPredict(ln.predictor, wv, nv, nwv, nev, nnv, neev, wwv, wpPred)
			}
			val := int32(diff + predVal)
			curRow[x] = val
			v3 := int64(val) << 3
			dst := &wpCur[xi]
			dst.err = int32(wpPred - v3)
			d0 := wst.lastSub[0] - v3
			m0 := d0 >> 63
			dst.sub[0] = uint32(((d0 ^ m0) - m0 + 3) >> 3)
			d1 := wst.lastSub[1] - v3
			m1 := d1 >> 63
			dst.sub[1] = uint32(((d1 ^ m1) - m1 + 3) >> 3)
			d2 := wst.lastSub[2] - v3
			m2 := d2 >> 63
			dst.sub[2] = uint32(((d2 ^ m2) - m2 + 3) >> 3)
			d3 := wst.lastSub[3] - v3
			m3 := d3 >> 63
			dst.sub[3] = uint32(((d3 ^ m3) - m3 + 3) >> 3)
		}
		fr.state, fr.bytePos, fr.buf, fr.bits = state, bytePos, buf, nbits
		if needProp9 && !needProp8 {
			lx := xEnd - 1
			prevProp9 = int64(curRow[lx-1]) + int64(prevRow[lx]) - int64(prevRow[lx-1])
		}
		return prevProp9, nil
	}
	if mode == 1 {
		state := fr.state
		buf := fr.buf
		nbits := fr.bits
		dataBytes := fr.data
		bytePos := fr.bytePos
		dataLimit := len(dataBytes) - 4
		if fr.overrun != 0 {
			dataLimit = -1
		}
		clusters := fr.clusters
		configs := fr.configs
		ansTable := fr.ansTable
		lzWin := fr.lzWindow
		lzMask := fr.lzWinMask
		lzMin := fr.lzMinSymbol
		lzRem := fr.lzNumToCopy
		lzCopy := fr.lzCopyPos
		lzDec := fr.lzNumDecoded
		for x := xStart; x < xEnd; x++ {
			wv := int64(curRow[x-1])
			nv := int64(prevRow[x])
			nwv := int64(prevRow[x-1])
			nev := int64(prevRow[x+1])
			nnv := int64(prev2Row[x])
			var neev, wwv int64
			if needNEE {
				neev = int64(prevRow[x+2])
			}
			if needWW {
				wwv = int64(curRow[x-2])
			}
			xi := x + 2
			wpPred, maxErr := wst.wpPredictInnerFast(xi, wv, nv, nwv, nev, nnv, needProp15)
			var p8 int32
			if needProp8 {
				curP9 := wv + nv - nwv
				p8 = int32(wv - prevProp9)
				prevProp9 = curP9
			}
			idx := uint32(0)
			for {
				nd := &nodes[idx]
				p := nd.property
				if p < 0 {
					break
				}
				var pv int32
				switch p {
				case 2:
					pv = prop2
				case 3:
					pv = int32(x)
				case 4:
					pv = absInt32Safe(nv)
				case 5:
					pv = absInt32Safe(wv)
				case 6:
					pv = int32(nv)
				case 7:
					pv = int32(wv)
				case 8:
					pv = p8
				case 9:
					pv = int32(wv + nv - nwv)
				case 10:
					pv = int32(wv - nwv)
				case 11:
					pv = int32(nwv - nv)
				case 12:
					pv = int32(nv - nev)
				case 13:
					pv = int32(nv - nnv)
				case 14:
					pv = int32(wv - wwv)
				case 15:
					pv = maxErr
				default:
					pv = props[p]
				}
				if pv > nd.value {
					idx = nd.left
				} else {
					idx = nd.right
				}
			}
			ln := &nodes[idx]
			var u uint32
			if lzRem > 0 {
				if lzCopy < lzDec {
					u = lzWin[lzCopy&lzMask]
				}
				lzCopy++
				lzRem--
				lzWin[lzDec&lzMask] = u
				lzDec++
			} else {
				cl := clusters[ln.ctx]
				e := ansTable[(uint32(cl)<<ansLogTabSize)|(state&ansTabMask)]
				tok := e & 0xff
				state = ((e>>20)+1)*(state>>ansLogTabSize) + ((e >> 8) & ansTabMask)
				if state < (1 << 16) {
					if nbits < 16 {
						if bytePos <= dataLimit {
							buf |= uint64(binary.LittleEndian.Uint32(dataBytes[bytePos:])) << uint(nbits)
							bytePos += 4
							nbits += 32
						} else {
							fr.bytePos, fr.buf, fr.bits = bytePos, buf, nbits
							fr.refill()
							bytePos, buf, nbits = fr.bytePos, fr.buf, fr.bits
							if nbits < 16 {
								fr.state, fr.lzNumToCopy, fr.lzCopyPos, fr.lzNumDecoded = state, lzRem, lzCopy, lzDec
								return prevProp9, fr.failEOF(16)
							}
						}
					}
					state = (state << 16) | uint32(buf&0xffff)
					buf >>= 16
					nbits -= 16
				}
				if tok >= lzMin {
					fr.state, fr.bytePos, fr.buf, fr.bits = state, bytePos, buf, nbits
					fr.lzNumToCopy, fr.lzCopyPos, fr.lzNumDecoded = lzRem, lzCopy, lzDec
					var uerr error
					u, uerr = fr.startLZ77Copy(tok, false)
					if uerr != nil {
						return prevProp9, uerr
					}
					state, bytePos, buf, nbits = fr.state, fr.bytePos, fr.buf, fr.bits
					lzRem, lzCopy, lzDec = fr.lzNumToCopy, fr.lzCopyPos, fr.lzNumDecoded
				} else {
					cfg := configs[cl]
					if tok < cfg.split {
						u = tok
					} else {
						fr.state, fr.bytePos, fr.buf, fr.bits = state, bytePos, buf, nbits
						fr.lzNumToCopy, fr.lzCopyPos, fr.lzNumDecoded = lzRem, lzCopy, lzDec
						var uerr error
						u, uerr = fr.readHybridFast(cfg, tok)
						if uerr != nil {
							return prevProp9, uerr
						}
						bytePos, buf, nbits = fr.bytePos, fr.buf, fr.bits
					}
					lzWin[lzDec&lzMask] = u
					lzDec++
				}
			}
			diff := int64(unpackSigned(u))*int64(ln.multiplier) + int64(ln.offset)
			var predVal int64
			if ln.predictor == 6 {
				predVal = (wpPred + 3) >> 3
			} else if ln.predictor == 5 {
				predVal = clamp64(wv+nv-nwv, min(wv, nv), max(wv, nv))
			} else {
				predVal = modPredict(ln.predictor, wv, nv, nwv, nev, nnv, neev, wwv, wpPred)
			}
			val := int32(diff + predVal)
			curRow[x] = val
			v3 := int64(val) << 3
			dst := &wpCur[xi]
			dst.err = int32(wpPred - v3)
			d0 := wst.lastSub[0] - v3
			m0 := d0 >> 63
			dst.sub[0] = uint32(((d0 ^ m0) - m0 + 3) >> 3)
			d1 := wst.lastSub[1] - v3
			m1 := d1 >> 63
			dst.sub[1] = uint32(((d1 ^ m1) - m1 + 3) >> 3)
			d2 := wst.lastSub[2] - v3
			m2 := d2 >> 63
			dst.sub[2] = uint32(((d2 ^ m2) - m2 + 3) >> 3)
			d3 := wst.lastSub[3] - v3
			m3 := d3 >> 63
			dst.sub[3] = uint32(((d3 ^ m3) - m3 + 3) >> 3)
		}
		fr.state, fr.bytePos, fr.buf, fr.bits = state, bytePos, buf, nbits
		fr.lzNumToCopy, fr.lzCopyPos, fr.lzNumDecoded = lzRem, lzCopy, lzDec
		if needProp9 && !needProp8 {
			lx := xEnd - 1
			prevProp9 = int64(curRow[lx-1]) + int64(prevRow[lx]) - int64(prevRow[lx-1])
		}
		return prevProp9, nil
	}
	if mode == 2 {
		buf := fr.buf
		nbits := fr.bits
		clusters := fr.clusters
		configs := fr.configs
		huff := fr.huff
		if len(nodes) == 1 && nodes[0].property < 0 {
			ln := nodes[0]
			cl := clusters[ln.ctx]
			cfg := configs[cl]
			ht := &huff[cl]
			root := &ht.root
			mul := int64(ln.multiplier)
			off := int64(ln.offset)
			pred := ln.predictor
			for x := xStart; x < xEnd; x++ {
				wv := int64(curRow[x-1])
				nv := int64(prevRow[x])
				nwv := int64(prevRow[x-1])
				nev := int64(prevRow[x+1])
				nnv := int64(prev2Row[x])
				var neev, wwv int64
				if needNEE {
					neev = int64(prevRow[x+2])
				}
				if needWW {
					wwv = int64(curRow[x-2])
				}
				xi := x + 2
				wpPred, _ := wst.wpPredictInnerFast(xi, wv, nv, nwv, nev, nnv, false)
				if nbits < 15 {
					fr.buf, fr.bits = buf, nbits
					fr.refill()
					buf, nbits = fr.buf, fr.bits
				}
				v := uint32(buf) & huffRootMask
				e := root[v]
				var tok uint32
				if e.bits != 0xff {
					b := int(e.bits)
					if nbits < b {
						fr.buf, fr.bits = buf, nbits
						return prevProp9, fr.failEOF(b)
					}
					buf >>= uint(b)
					nbits -= b
					tok = uint32(e.sym)
				} else {
					fr.buf, fr.bits = buf, nbits
					var perr error
					tok, perr = fr.readPrefixSlow(ht, v)
					if perr != nil {
						return prevProp9, perr
					}
					buf, nbits = fr.buf, fr.bits
				}
				var u uint32
				if tok < cfg.split {
					u = tok
				} else {
					fr.buf, fr.bits = buf, nbits
					var uerr error
					u, uerr = fr.readHybridFast(cfg, tok)
					if uerr != nil {
						return prevProp9, uerr
					}
					buf, nbits = fr.buf, fr.bits
				}
				diff := int64(unpackSigned(u))*mul + off
				var predVal int64
				if pred == 6 {
					predVal = (wpPred + 3) >> 3
				} else if pred == 5 {
					predVal = clamp64(wv+nv-nwv, min(wv, nv), max(wv, nv))
				} else {
					predVal = modPredict(pred, wv, nv, nwv, nev, nnv, neev, wwv, wpPred)
				}
				val := int32(diff + predVal)
				curRow[x] = val
				v3 := int64(val) << 3
				dst := &wpCur[xi]
				dst.err = int32(wpPred - v3)
				d0 := wst.lastSub[0] - v3
				m0 := d0 >> 63
				dst.sub[0] = uint32(((d0 ^ m0) - m0 + 3) >> 3)
				d1 := wst.lastSub[1] - v3
				m1 := d1 >> 63
				dst.sub[1] = uint32(((d1 ^ m1) - m1 + 3) >> 3)
				d2 := wst.lastSub[2] - v3
				m2 := d2 >> 63
				dst.sub[2] = uint32(((d2 ^ m2) - m2 + 3) >> 3)
				d3 := wst.lastSub[3] - v3
				m3 := d3 >> 63
				dst.sub[3] = uint32(((d3 ^ m3) - m3 + 3) >> 3)
			}
			fr.buf, fr.bits = buf, nbits
			return prevProp9, nil
		}
		for x := xStart; x < xEnd; x++ {
			wv := int64(curRow[x-1])
			nv := int64(prevRow[x])
			nwv := int64(prevRow[x-1])
			nev := int64(prevRow[x+1])
			nnv := int64(prev2Row[x])
			var neev, wwv int64
			if needNEE {
				neev = int64(prevRow[x+2])
			}
			if needWW {
				wwv = int64(curRow[x-2])
			}
			xi := x + 2
			wpPred, maxErr := wst.wpPredictInnerFast(xi, wv, nv, nwv, nev, nnv, needProp15)
			var p8 int32
			if needProp8 {
				curP9 := wv + nv - nwv
				p8 = int32(wv - prevProp9)
				prevProp9 = curP9
			}
			idx := uint32(0)
			for {
				nd := &nodes[idx]
				p := nd.property
				if p < 0 {
					break
				}
				var pv int32
				switch p {
				case 2:
					pv = prop2
				case 3:
					pv = int32(x)
				case 4:
					pv = absInt32Safe(nv)
				case 5:
					pv = absInt32Safe(wv)
				case 6:
					pv = int32(nv)
				case 7:
					pv = int32(wv)
				case 8:
					pv = p8
				case 9:
					pv = int32(wv + nv - nwv)
				case 10:
					pv = int32(wv - nwv)
				case 11:
					pv = int32(nwv - nv)
				case 12:
					pv = int32(nv - nev)
				case 13:
					pv = int32(nv - nnv)
				case 14:
					pv = int32(wv - wwv)
				case 15:
					pv = maxErr
				default:
					pv = props[p]
				}
				if pv > nd.value {
					idx = nd.left
				} else {
					idx = nd.right
				}
			}
			ln := &nodes[idx]
			cl := clusters[ln.ctx]
			ht := &huff[cl]
			if nbits < 15 {
				fr.buf, fr.bits = buf, nbits
				fr.refill()
				buf, nbits = fr.buf, fr.bits
			}
			v := uint32(buf) & huffRootMask
			e := ht.root[v]
			var tok uint32
			if e.bits != 0xff {
				b := int(e.bits)
				if nbits < b {
					fr.buf, fr.bits = buf, nbits
					return prevProp9, fr.failEOF(b)
				}
				buf >>= uint(b)
				nbits -= b
				tok = uint32(e.sym)
			} else {
				fr.buf, fr.bits = buf, nbits
				var perr error
				tok, perr = fr.readPrefixSlow(ht, v)
				if perr != nil {
					return prevProp9, perr
				}
				buf, nbits = fr.buf, fr.bits
			}
			cfg := configs[cl]
			var u uint32
			if tok < cfg.split {
				u = tok
			} else {
				fr.buf, fr.bits = buf, nbits
				var uerr error
				u, uerr = fr.readHybridFast(cfg, tok)
				if uerr != nil {
					return prevProp9, uerr
				}
				buf, nbits = fr.buf, fr.bits
			}
			diff := int64(unpackSigned(u))*int64(ln.multiplier) + int64(ln.offset)
			var predVal int64
			if ln.predictor == 6 {
				predVal = (wpPred + 3) >> 3
			} else if ln.predictor == 5 {
				predVal = clamp64(wv+nv-nwv, min(wv, nv), max(wv, nv))
			} else {
				predVal = modPredict(ln.predictor, wv, nv, nwv, nev, nnv, neev, wwv, wpPred)
			}
			val := int32(diff + predVal)
			curRow[x] = val
			v3 := int64(val) << 3
			dst := &wpCur[xi]
			dst.err = int32(wpPred - v3)
			d0 := wst.lastSub[0] - v3
			m0 := d0 >> 63
			dst.sub[0] = uint32(((d0 ^ m0) - m0 + 3) >> 3)
			d1 := wst.lastSub[1] - v3
			m1 := d1 >> 63
			dst.sub[1] = uint32(((d1 ^ m1) - m1 + 3) >> 3)
			d2 := wst.lastSub[2] - v3
			m2 := d2 >> 63
			dst.sub[2] = uint32(((d2 ^ m2) - m2 + 3) >> 3)
			d3 := wst.lastSub[3] - v3
			m3 := d3 >> 63
			dst.sub[3] = uint32(((d3 ^ m3) - m3 + 3) >> 3)
		}
		fr.buf, fr.bits = buf, nbits
		if needProp9 && !needProp8 {
			lx := xEnd - 1
			prevProp9 = int64(curRow[lx-1]) + int64(prevRow[lx]) - int64(prevRow[lx-1])
		}
		return prevProp9, nil
	}
	for x := xStart; x < xEnd; x++ {
		wv := int64(curRow[x-1])
		nv := int64(prevRow[x])
		nwv := int64(prevRow[x-1])
		nev := int64(prevRow[x+1])
		nnv := int64(prev2Row[x])
		var neev, wwv int64
		if needNEE {
			neev = int64(prevRow[x+2])
		}
		if needWW {
			wwv = int64(curRow[x-2])
		}
		xi := x + 2
		wpPred, maxErr := wst.wpPredictInnerFast(xi, wv, nv, nwv, nev, nnv, needProp15)
		var p8 int32
		if needProp8 {
			curP9 := wv + nv - nwv
			p8 = int32(wv - prevProp9)
			prevProp9 = curP9
		}
		idx := uint32(0)
		for {
			nd := &nodes[idx]
			p := nd.property
			if p < 0 {
				break
			}
			var pv int32
			switch p {
			case 2:
				pv = prop2
			case 3:
				pv = int32(x)
			case 4:
				pv = absInt32Safe(nv)
			case 5:
				pv = absInt32Safe(wv)
			case 6:
				pv = int32(nv)
			case 7:
				pv = int32(wv)
			case 8:
				pv = p8
			case 9:
				pv = int32(wv + nv - nwv)
			case 10:
				pv = int32(wv - nwv)
			case 11:
				pv = int32(nwv - nv)
			case 12:
				pv = int32(nv - nev)
			case 13:
				pv = int32(nv - nnv)
			case 14:
				pv = int32(wv - wwv)
			case 15:
				pv = maxErr
			default:
				pv = props[p]
			}
			if pv > nd.value {
				idx = nd.left
			} else {
				idx = nd.right
			}
		}
		ln := &nodes[idx]
		u, err := fr.readUintPrefixLZ(int(ln.ctx))
		if err != nil {
			return prevProp9, err
		}
		diff := int64(unpackSigned(u))*int64(ln.multiplier) + int64(ln.offset)
		var predVal int64
		if ln.predictor == 6 {
			predVal = (wpPred + 3) >> 3
		} else if ln.predictor == 5 {
			predVal = clamp64(wv+nv-nwv, min(wv, nv), max(wv, nv))
		} else {
			predVal = modPredict(ln.predictor, wv, nv, nwv, nev, nnv, neev, wwv, wpPred)
		}
		val := int32(diff + predVal)
		curRow[x] = val
		v3 := int64(val) << 3
		dst := &wpCur[xi]
		dst.err = int32(wpPred - v3)
		d0 := wst.lastSub[0] - v3
		m0 := d0 >> 63
		dst.sub[0] = uint32(((d0 ^ m0) - m0 + 3) >> 3)
		d1 := wst.lastSub[1] - v3
		m1 := d1 >> 63
		dst.sub[1] = uint32(((d1 ^ m1) - m1 + 3) >> 3)
		d2 := wst.lastSub[2] - v3
		m2 := d2 >> 63
		dst.sub[2] = uint32(((d2 ^ m2) - m2 + 3) >> 3)
		d3 := wst.lastSub[3] - v3
		m3 := d3 >> 63
		dst.sub[3] = uint32(((d3 ^ m3) - m3 + 3) >> 3)
	}
	if needProp9 && !needProp8 {
		lx := xEnd - 1
		prevProp9 = int64(curRow[lx-1]) + int64(prevRow[lx]) - int64(prevRow[lx-1])
	}
	return prevProp9, nil
}

// decodeModularInnerNoWPRow 无闭包零边界分支解码未启用WP且无前序参考通道的内区扫描行，按需计算MA属性并对rANS模式寄存器化
// 入参: curRow 当前行切片, prevRow 上一行切片, prev2Row 上两行切片, xStart 内区起始横坐标, xEnd 内区结束横坐标, nodes 局部MA子树, props 属性数组, fr 寄存器化熵读取器, propMask 属性掩码, mode 熵解码特化模式, needNE 是否需读取右上邻, needNN 是否需读取上两行, needNEE 是否需读取右上两列, needWW 是否需读取左两列, prevProp9 上一像素属性9初值
// 返回: int64 行尾更新后的属性9值, error 熵解码错误
func decodeModularInnerNoWPRow(curRow, prevRow, prev2Row []int32, xStart, xEnd int, nodes []maNode, props []int32, fr *entropyFastReader, propMask uint32, mode int, needNE, needNN, needNEE, needWW bool, prevProp9 int64) (int64, error) {
	_ = curRow[xEnd-1]
	_ = prevRow[xEnd-1]
	prop2 := props[2]
	needProp8 := (propMask & (1 << 8)) != 0
	needProp9 := (propMask & (1 << 9)) != 0
	if mode == 0 {
		state := fr.state
		buf := fr.buf
		nbits := fr.bits
		dataBytes := fr.data
		bytePos := fr.bytePos
		dataLimit := len(dataBytes) - 4
		if fr.overrun != 0 {
			dataLimit = -1
		}
		clusters := fr.clusters
		configs := fr.configs
		ansTable := fr.ansTable
		for x := xStart; x < xEnd; x++ {
			wv := int64(curRow[x-1])
			nv := int64(prevRow[x])
			nwv := int64(prevRow[x-1])
			var nev, nnv, neev, wwv int64
			if needNE {
				nev = int64(prevRow[x+1])
			}
			if needNN {
				nnv = int64(prev2Row[x])
			}
			if needNEE {
				neev = int64(prevRow[x+2])
			}
			if needWW {
				wwv = int64(curRow[x-2])
			}
			var p8 int32
			if needProp8 {
				curP9 := wv + nv - nwv
				p8 = int32(wv - prevProp9)
				prevProp9 = curP9
			}
			idx := uint32(0)
			for {
				nd := &nodes[idx]
				p := nd.property
				if p < 0 {
					break
				}
				var pv int32
				switch p {
				case 2:
					pv = prop2
				case 3:
					pv = int32(x)
				case 4:
					pv = absInt32Safe(nv)
				case 5:
					pv = absInt32Safe(wv)
				case 6:
					pv = int32(nv)
				case 7:
					pv = int32(wv)
				case 8:
					pv = p8
				case 9:
					pv = int32(wv + nv - nwv)
				case 10:
					pv = int32(wv - nwv)
				case 11:
					pv = int32(nwv - nv)
				case 12:
					pv = int32(nv - nev)
				case 13:
					pv = int32(nv - nnv)
				case 14:
					pv = int32(wv - wwv)
				default:
					pv = props[p]
				}
				if pv > nd.value {
					idx = nd.left
				} else {
					idx = nd.right
				}
			}
			ln := &nodes[idx]
			cl := clusters[ln.ctx]
			e := ansTable[(uint32(cl)<<ansLogTabSize)|(state&ansTabMask)]
			tok := e & 0xff
			state = ((e>>20)+1)*(state>>ansLogTabSize) + ((e >> 8) & ansTabMask)
			if state < (1 << 16) {
				if nbits < 16 {
					if bytePos <= dataLimit {
						buf |= uint64(binary.LittleEndian.Uint32(dataBytes[bytePos:])) << uint(nbits)
						bytePos += 4
						nbits += 32
					} else {
						fr.bytePos, fr.buf, fr.bits = bytePos, buf, nbits
						fr.refill()
						bytePos, buf, nbits = fr.bytePos, fr.buf, fr.bits
						if nbits < 16 {
							fr.state = state
							return prevProp9, fr.failEOF(16)
						}
					}
				}
				state = (state << 16) | uint32(buf&0xffff)
				buf >>= 16
				nbits -= 16
			}
			cfg := configs[cl]
			var u uint32
			if tok < cfg.split {
				u = tok
			} else {
				fr.state, fr.bytePos, fr.buf, fr.bits = state, bytePos, buf, nbits
				var uerr error
				u, uerr = fr.readHybridFast(cfg, tok)
				if uerr != nil {
					return prevProp9, uerr
				}
				bytePos, buf, nbits = fr.bytePos, fr.buf, fr.bits
			}
			diff := int64(unpackSigned(u))*int64(ln.multiplier) + int64(ln.offset)
			var predVal int64
			if ln.predictor == 5 {
				predVal = clamp64(wv+nv-nwv, min(wv, nv), max(wv, nv))
			} else if ln.predictor == 0 {
				predVal = 0
			} else {
				predVal = modPredict(ln.predictor, wv, nv, nwv, nev, nnv, neev, wwv, 0)
			}
			curRow[x] = int32(diff + predVal)
		}
		fr.state, fr.bytePos, fr.buf, fr.bits = state, bytePos, buf, nbits
		if needProp9 && !needProp8 && xEnd > xStart {
			lx := xEnd - 1
			prevProp9 = int64(curRow[lx-1]) + int64(prevRow[lx]) - int64(prevRow[lx-1])
		}
		return prevProp9, nil
	}
	if mode == 2 {
		buf := fr.buf
		nbits := fr.bits
		clusters := fr.clusters
		configs := fr.configs
		huff := fr.huff
		for x := xStart; x < xEnd; x++ {
			wv := int64(curRow[x-1])
			nv := int64(prevRow[x])
			nwv := int64(prevRow[x-1])
			var nev, nnv, neev, wwv int64
			if needNE {
				nev = int64(prevRow[x+1])
			}
			if needNN {
				nnv = int64(prev2Row[x])
			}
			if needNEE {
				neev = int64(prevRow[x+2])
			}
			if needWW {
				wwv = int64(curRow[x-2])
			}
			var p8 int32
			if needProp8 {
				curP9 := wv + nv - nwv
				p8 = int32(wv - prevProp9)
				prevProp9 = curP9
			}
			idx := uint32(0)
			for {
				nd := &nodes[idx]
				p := nd.property
				if p < 0 {
					break
				}
				var pv int32
				switch p {
				case 2:
					pv = prop2
				case 3:
					pv = int32(x)
				case 4:
					pv = absInt32Safe(nv)
				case 5:
					pv = absInt32Safe(wv)
				case 6:
					pv = int32(nv)
				case 7:
					pv = int32(wv)
				case 8:
					pv = p8
				case 9:
					pv = int32(wv + nv - nwv)
				case 10:
					pv = int32(wv - nwv)
				case 11:
					pv = int32(nwv - nv)
				case 12:
					pv = int32(nv - nev)
				case 13:
					pv = int32(nv - nnv)
				case 14:
					pv = int32(wv - wwv)
				default:
					pv = props[p]
				}
				if pv > nd.value {
					idx = nd.left
				} else {
					idx = nd.right
				}
			}
			ln := &nodes[idx]
			cl := clusters[ln.ctx]
			ht := &huff[cl]
			if nbits < 15 {
				fr.buf, fr.bits = buf, nbits
				fr.refill()
				buf, nbits = fr.buf, fr.bits
			}
			v := uint32(buf) & huffRootMask
			e := ht.root[v]
			var tok uint32
			if e.bits != 0xff {
				b := int(e.bits)
				if nbits < b {
					fr.buf, fr.bits = buf, nbits
					return prevProp9, fr.failEOF(b)
				}
				buf >>= uint(b)
				nbits -= b
				tok = uint32(e.sym)
			} else {
				fr.buf, fr.bits = buf, nbits
				var perr error
				tok, perr = fr.readPrefixSlow(ht, v)
				if perr != nil {
					return prevProp9, perr
				}
				buf, nbits = fr.buf, fr.bits
			}
			cfg := configs[cl]
			var u uint32
			if tok < cfg.split {
				u = tok
			} else {
				fr.buf, fr.bits = buf, nbits
				var uerr error
				u, uerr = fr.readHybridFast(cfg, tok)
				if uerr != nil {
					return prevProp9, uerr
				}
				buf, nbits = fr.buf, fr.bits
			}
			diff := int64(unpackSigned(u))*int64(ln.multiplier) + int64(ln.offset)
			var predVal int64
			if ln.predictor == 5 {
				predVal = clamp64(wv+nv-nwv, min(wv, nv), max(wv, nv))
			} else if ln.predictor == 0 {
				predVal = 0
			} else {
				predVal = modPredict(ln.predictor, wv, nv, nwv, nev, nnv, neev, wwv, 0)
			}
			curRow[x] = int32(diff + predVal)
		}
		fr.buf, fr.bits = buf, nbits
		if needProp9 && !needProp8 && xEnd > xStart {
			lx := xEnd - 1
			prevProp9 = int64(curRow[lx-1]) + int64(prevRow[lx]) - int64(prevRow[lx-1])
		}
		return prevProp9, nil
	}
	for x := xStart; x < xEnd; x++ {
		wv := int64(curRow[x-1])
		nv := int64(prevRow[x])
		nwv := int64(prevRow[x-1])
		var nev, nnv, neev, wwv int64
		if needNE {
			nev = int64(prevRow[x+1])
		}
		if needNN {
			nnv = int64(prev2Row[x])
		}
		if needNEE {
			neev = int64(prevRow[x+2])
		}
		if needWW {
			wwv = int64(curRow[x-2])
		}
		var p8 int32
		if needProp8 {
			curP9 := wv + nv - nwv
			p8 = int32(wv - prevProp9)
			prevProp9 = curP9
		}
		idx := uint32(0)
		for {
			nd := &nodes[idx]
			p := nd.property
			if p < 0 {
				break
			}
			var pv int32
			switch p {
			case 2:
				pv = prop2
			case 3:
				pv = int32(x)
			case 4:
				pv = absInt32Safe(nv)
			case 5:
				pv = absInt32Safe(wv)
			case 6:
				pv = int32(nv)
			case 7:
				pv = int32(wv)
			case 8:
				pv = p8
			case 9:
				pv = int32(wv + nv - nwv)
			case 10:
				pv = int32(wv - nwv)
			case 11:
				pv = int32(nwv - nv)
			case 12:
				pv = int32(nv - nev)
			case 13:
				pv = int32(nv - nnv)
			case 14:
				pv = int32(wv - wwv)
			default:
				pv = props[p]
			}
			if pv > nd.value {
				idx = nd.left
			} else {
				idx = nd.right
			}
		}
		ln := &nodes[idx]
		var u uint32
		var err error
		if mode == 1 {
			u, err = fr.readUintANSLZ(int(ln.ctx))
		} else {
			u, err = fr.readUintPrefixLZ(int(ln.ctx))
		}
		if err != nil {
			return prevProp9, err
		}
		diff := int64(unpackSigned(u))*int64(ln.multiplier) + int64(ln.offset)
		var predVal int64
		if ln.predictor == 5 {
			predVal = clamp64(wv+nv-nwv, min(wv, nv), max(wv, nv))
		} else if ln.predictor == 0 {
			predVal = 0
		} else {
			predVal = modPredict(ln.predictor, wv, nv, nwv, nev, nnv, neev, wwv, 0)
		}
		curRow[x] = int32(diff + predVal)
	}
	if needProp9 && !needProp8 && xEnd > xStart {
		lx := xEnd - 1
		prevProp9 = int64(curRow[lx-1]) + int64(prevRow[lx]) - int64(prevRow[lx-1])
	}
	return prevProp9, nil
}

// decodeModularChannel 使用元自适应决策树、属性掩码静态裁剪、三段零分支内区与寄存器化熵解码逐像素解码单个Modular通道
// 入参: br 源位读取器, mi 所属Modular图像, chIdx 目标通道索引, tree 元自适应决策树, streamIdx 当前子流索引, wp 加权预测器参数
// 返回: error 解码错误
func decodeModularChannel(br *bitReader, mi *modularImage, chIdx int, tree *maTree, streamIdx int, wp wpParams) error {
	ch := &mi.channels[chIdx]
	w, h := ch.w, ch.h
	if ch.data == nil {
		if mi.usePool {
			b := getModInt32Buf(w * h)
			mi.poolBufs = append(mi.poolBufs, b)
			ch.data = b.data
		} else {
			ch.data = make([]int32, w*h)
		}
	}
	var nodes []maNode
	var localUsesWP bool
	var localUsesPrev bool
	var localMaxProp int32
	var propMask uint32
	var predMask uint16
	if !tree.hasChOrStreamProp || len(tree.nodes) <= 1 {
		nodes = tree.nodes
		localUsesWP = tree.usesWP
		localUsesPrev = tree.usesPrevRefs
		localMaxProp = tree.maxProperty
		propMask = tree.usedPropMask
		predMask = tree.usedPredMask
	} else {
		nodes, localUsesWP, localUsesPrev, localMaxProp, propMask, predMask = filterMATree(tree.nodes, int32(chIdx), int32(streamIdx))
	}
	ed := tree.ed
	if len(nodes) == 1 && nodes[0].property < 0 && nodes[0].predictor != 6 {
		if err := decodeModularSingleLeaf(br, ed, ch.data, w, h, nodes[0]); err != nil {
			return err
		}
		ch.decoded = true
		return nil
	}
	var prevPlans []prevRefPlan
	if localUsesPrev {
		prevPlans = buildPrevRefPlans(mi, chIdx, nodes)
	}
	propLen := max(16, int(localMaxProp)+1)
	if len(prevPlans) > 0 {
		lastBase := prevPlans[len(prevPlans)-1].propBase + 4
		if lastBase > propLen {
			propLen = lastBase
		}
	}
	var propsBuf [64]int32
	var props []int32
	if propLen <= len(propsBuf) {
		props = propsBuf[:propLen]
	} else {
		props = make([]int32, propLen)
	}
	var wst *wpState
	if localUsesWP {
		wst = getWPState(wp, w)
		defer putWPState(wst)
	}
	var fr entropyFastReader
	if err := fr.initWithHint(ed, br, w*h); err != nil {
		return err
	}
	defer fr.sync()
	mode := 0
	if ed.usePrefix {
		mode |= 2
	}
	if ed.lz77.enabled {
		mode |= 1
	}
	needProp2 := (propMask & (1 << 2)) != 0
	needWW := (propMask&(1<<14)) != 0 || (predMask&((1<<9)|(1<<13))) != 0
	needNEE := (predMask & (1 << 13)) != 0
	needNN := (propMask&(1<<13)) != 0 || (predMask&(1<<13)) != 0 || localUsesWP
	needNE := (propMask&(1<<12)) != 0 || (predMask&((1<<7)|(1<<12)|(1<<13))) != 0 || localUsesWP
	xInStart := 1
	xInEnd := w - 1
	yInStart := 1
	if localUsesWP || needWW {
		xInStart = 2
	}
	if needNEE {
		xInEnd = w - 2
	}
	if needNN {
		yInStart = 2
	}
	data := ch.data
	noPrev := len(prevPlans) == 0
	for y := range h {
		if wst != nil && y > 0 {
			wst.nextRow()
		}
		if needProp2 {
			props[2] = int32(y)
		}
		rowOff := y * w
		var prevProp9 int64
		if y < yInStart || xInStart >= xInEnd {
			for x := range w {
				wv, nv, nwv, nev, nnv, neev, wwv := modNeighbors(data, w, x, y)
				if err := decodeModularPixelSlow(data, w, x, y, rowOff, wv, nv, nwv, nev, nnv, neev, wwv, false, nodes, prevPlans, props, wst, &fr, propMask, mode, &prevProp9); err != nil {
					return err
				}
			}
			continue
		}
		curRow := data[rowOff : rowOff+w]
		prevRow := data[rowOff-w : rowOff]
		var prev2Row []int32
		if y > 1 {
			prev2Row = data[rowOff-2*w : rowOff-w]
		}
		for x := range xInStart {
			wv, nv, nwv, nev, nnv, neev, wwv := modNeighbors(data, w, x, y)
			if err := decodeModularPixelSlow(data, w, x, y, rowOff, wv, nv, nwv, nev, nnv, neev, wwv, false, nodes, prevPlans, props, wst, &fr, propMask, mode, &prevProp9); err != nil {
				return err
			}
		}
		if noPrev {
			var err error
			if wst != nil {
				prevProp9, err = decodeModularInnerWPRow(curRow, prevRow, prev2Row, xInStart, xInEnd, nodes, props, wst, &fr, propMask, mode, needNEE, needWW, prevProp9)
			} else {
				prevProp9, err = decodeModularInnerNoWPRow(curRow, prevRow, prev2Row, xInStart, xInEnd, nodes, props, &fr, propMask, mode, needNE, needNN, needNEE, needWW, prevProp9)
			}
			if err != nil {
				return err
			}
		} else {
			for x := xInStart; x < xInEnd; x++ {
				wv := int64(curRow[x-1])
				nv := int64(prevRow[x])
				nwv := int64(prevRow[x-1])
				var nev, nnv, neev, wwv int64
				if needNE {
					nev = int64(prevRow[x+1])
				}
				if needNN {
					nnv = int64(prev2Row[x])
				}
				if needNEE {
					neev = int64(prevRow[x+2])
				}
				if needWW {
					wwv = int64(curRow[x-2])
				}
				if err := decodeModularPixelSlow(data, w, x, y, rowOff, wv, nv, nwv, nev, nnv, neev, wwv, true, nodes, prevPlans, props, wst, &fr, propMask, mode, &prevProp9); err != nil {
					return err
				}
			}
		}
		for x := xInEnd; x < w; x++ {
			wv, nv, nwv, nev, nnv, neev, wwv := modNeighbors(data, w, x, y)
			if err := decodeModularPixelSlow(data, w, x, y, rowOff, wv, nv, nwv, nev, nnv, neev, wwv, false, nodes, prevPlans, props, wst, &fr, propMask, mode, &prevProp9); err != nil {
				return err
			}
		}
	}
	ch.decoded = true
	return nil
}

// decodeModularSubstreamCtx 在上下文取消控制下解析并解码单个Modular子流的变换头、决策树与通道数据
// 入参: ctx 用于取消控制的上下文, br 源位读取器, mi 目标Modular图像, globalTree 可选全局元自适应决策树, streamIdx 子流索引, maxDim 仅解码宽高不超过该阈值的通道，0表示不限, doInverse 解码后是否立即执行逆变换
// 返回: error 取消、解码或逆变换错误
func decodeModularSubstreamCtx(ctx context.Context, br *bitReader, mi *modularImage, globalTree *maTree, streamIdx int, maxDim int, doInverse bool) error {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return err
	}
	if len(mi.channels) == 0 {
		return nil
	}
	useGlobal, err := br.readBool()
	if err != nil {
		return err
	}
	wp, err := readWPHeader(br)
	if err != nil {
		return err
	}
	mi.wp = wp
	nbTransforms, err := br.readU32(0, 0, 1, 0, 2, 4, 18, 8)
	if err != nil {
		return err
	}
	if nbTransforms > 0 {
		mi.transforms = make([]modularTransform, nbTransforms)
		for i := range nbTransforms {
			tr, err := readModularTransform(br)
			if err != nil {
				return err
			}
			if err := applyTransformMeta(mi, &tr); err != nil {
				return err
			}
			mi.transforms[i] = tr
		}
	}
	maxW := uint32(0)
	if maxDim > 0 {
		lfgd := maxDim * 8
		seenLarge := false
		for i := mi.nbMetaChannels; i < len(mi.channels); i++ {
			ch := &mi.channels[i]
			if ch.w == 0 || ch.h == 0 {
				continue
			}
			if !seenLarge {
				if ch.w <= maxDim && ch.h <= maxDim {
					continue
				}
				seenLarge = true
			}
			if ch.hshift < 0 || ch.vshift < 0 {
				continue
			}
			maxShift := max(ch.hshift, ch.vshift)
			if maxShift > 30 {
				return formatErr("modular", "invalid channel shift")
			}
			if ch.hshift >= 3 && ch.vshift >= 3 {
				if (lfgd >> maxShift) <= 0 {
					return formatErr("modular", "channel shift exceeds LF group dimension")
				}
			} else if (maxDim >> maxShift) <= 0 {
				return formatErr("modular", "channel shift exceeds group dimension")
			}
		}
	}
	var toDecode []int
	for i := range mi.channels {
		ch := &mi.channels[i]
		if ch.w == 0 || ch.h == 0 {
			ch.decoded = true
			continue
		}
		if maxDim > 0 && i >= mi.nbMetaChannels && (ch.w > maxDim || ch.h > maxDim) {
			break
		}
		toDecode = append(toDecode, i)
		if uint32(ch.w) > maxW {
			maxW = uint32(ch.w)
		}
	}
	if len(toDecode) > 0 {
		tree := globalTree
		if !useGlobal {
			tree, err = decodeMATreeCtx(ctx, br)
			if err != nil {
				return err
			}
			defer tree.release()
		}
		if tree == nil {
			return formatErr("modular", "use_global_tree without global tree")
		}
		ed := tree.ed.cloneForStream(maxW)
		defer ed.releaseWindow()
		if ed.lz77.enabled {
			var totalSyms uint64
			for _, i := range toDecode {
				ch := &mi.channels[i]
				totalSyms += uint64(ch.w) * uint64(ch.h)
			}
			if totalSyms > uint64(lz77WinSize) {
				ed.ensureLZ77Capacity(lz77WinSize)
			} else if totalSyms > 0 {
				ed.ensureLZ77Capacity(int(totalSyms))
			}
		}
		localTree := &maTree{
			nodes:             tree.nodes,
			ed:                ed,
			usesWP:            tree.usesWP,
			usesPrevRefs:      tree.usesPrevRefs,
			hasChOrStreamProp: tree.hasChOrStreamProp,
			maxProperty:       tree.maxProperty,
			usedPropMask:      tree.usedPropMask,
			usedPredMask:      tree.usedPredMask,
		}
		for _, i := range toDecode {
			if err := decodeModularChannel(br, mi, i, localTree, streamIdx, wp); err != nil {
				return err
			}
		}
		if err := ed.finish(br); err != nil {
			return err
		}
	}
	if doInverse {
		if err := applyInverseTransforms(mi); err != nil {
			return err
		}
	}
	return nil
}

// applyInverseTransforms 按编码逆序对Modular图像依次执行全部已记录变换的逆变换
// 入参: mi 目标Modular图像
// 返回: error 逆变换错误
func applyInverseTransforms(mi *modularImage) error {
	return applyInverseTransformsReduced(mi, 0)
}

// applyInverseTransformsReduced 按编码逆序对Modular图像执行逆变换，minShift大于0时在Squeeze阶梯保留目标缩减移位以低内存输出缩略图
// 入参: mi 目标Modular图像, minShift 目标最小Squeeze移位（0表示完整全分辨率逆变换，1/2/3分别对应1/2、1/4、1/8）
// 返回: error 逆变换错误
func applyInverseTransformsReduced(mi *modularImage, minShift int) error {
	for i := len(mi.transforms) - 1; i >= 0; i-- {
		tr := &mi.transforms[i]
		switch tr.id {
		case modTransformRCT:
			if err := inverseRCT(mi, tr); err != nil {
				return err
			}
		case modTransformPalette:
			if err := inversePalette(mi, tr); err != nil {
				return err
			}
		case modTransformSqueeze:
			if err := inverseSqueezeReduced(mi, tr, minShift); err != nil {
				return err
			}
		}
	}
	return nil
}

// canApplyInverseTransformsReduced 仅基于通道元信息预演降采样逆变换，提前判定是否存在RCT或XYB主色通道尺寸不匹配
// 入参: mi 目标Modular图像, minShift 目标最小Squeeze移位, needEqualColor 是否要求前3个主色通道最终宽高一致
// 返回: bool 预演通过且无尺寸冲突时返回true
func canApplyInverseTransformsReduced(mi *modularImage, minShift int, needEqualColor bool) bool {
	type chDim struct {
		w, h, hshift, vshift int
	}
	dims := make([]chDim, len(mi.channels))
	for i, ch := range mi.channels {
		dims[i] = chDim{w: ch.w, h: ch.h, hshift: ch.hshift, vshift: ch.vshift}
	}
	for i := len(mi.transforms) - 1; i >= 0; i-- {
		tr := &mi.transforms[i]
		switch tr.id {
		case modTransformRCT:
			if tr.beginC < 0 || tr.beginC+2 >= len(dims) {
				return false
			}
			n0 := dims[tr.beginC].w * dims[tr.beginC].h
			if dims[tr.beginC+1].w*dims[tr.beginC+1].h != n0 || dims[tr.beginC+2].w*dims[tr.beginC+2].h != n0 {
				return false
			}
		case modTransformPalette:
			if len(dims) < 2 || tr.beginC+1 >= len(dims) {
				return false
			}
			src := dims[tr.beginC+1]
			expanded := make([]chDim, tr.numC)
			for c := range tr.numC {
				expanded[c] = src
			}
			next := make([]chDim, 0, len(dims)-2+tr.numC)
			next = append(next, dims[1:tr.beginC+1]...)
			next = append(next, expanded...)
			next = append(next, dims[tr.beginC+2:]...)
			dims = next
		case modTransformSqueeze:
			for j := len(tr.sp) - 1; j >= 0; j-- {
				p := tr.sp[j]
				begin := p.beginC
				end := begin + p.numC - 1
				r := len(dims) + begin - end - 1
				if p.inPlace {
					r = end + 1
				}
				for c := begin; c <= end; c++ {
					if c < 0 || c >= len(dims) || r < 0 || r >= len(dims) || c == r {
						return false
					}
					in1 := dims[c]
					in2 := dims[r]
					skipStep := false
					if minShift > 0 {
						if p.horizontal && in1.hshift <= minShift {
							skipStep = true
						} else if !p.horizontal && in1.vshift <= minShift {
							skipStep = true
						}
					}
					if !skipStep {
						if p.horizontal {
							if in1.h != in2.h || in1.w < in2.w || in1.w-in2.w > 1 {
								return false
							}
							hs := in1.hshift
							if hs > 0 {
								hs--
							}
							dims[c] = chDim{w: in1.w + in2.w, h: in1.h, hshift: hs, vshift: in1.vshift}
						} else {
							if in1.w != in2.w || in1.h < in2.h || in1.h-in2.h > 1 {
								return false
							}
							vs := in1.vshift
							if vs > 0 {
								vs--
							}
							dims[c] = chDim{w: in1.w, h: in1.h + in2.h, hshift: in1.hshift, vshift: vs}
						}
					}
					dims = append(dims[:r], dims[r+1:]...)
				}
			}
		}
	}
	if needEqualColor && len(dims) >= 3 {
		if dims[1].w != dims[0].w || dims[1].h != dims[0].h || dims[2].w != dims[0].w || dims[2].h != dims[0].h {
			return false
		}
	}
	return true
}

// inverseRCT 对Modular图像中的连续三个通道执行可逆颜色逆变换与通道置换，外提变换类型与置换映射以消除热循环分支
// 入参: mi 目标Modular图像, tr RCT变换参数
// 返回: error 通道越界或长度不匹配错误
func inverseRCT(mi *modularImage, tr *modularTransform) error {
	if tr.beginC < 0 || tr.beginC+2 >= len(mi.channels) {
		return formatErr("modular", "inverse RCT channel out of bounds")
	}
	c0 := mi.channels[tr.beginC].data
	c1 := mi.channels[tr.beginC+1].data
	c2 := mi.channels[tr.beginC+2].data
	n := len(c0)
	if len(c1) != n || len(c2) != n {
		return formatErr("modular", "inverse RCT channel length mismatch")
	}
	if n == 0 || tr.rctType == 0 {
		return nil
	}
	perm := tr.rctType / 7
	typ := int64(tr.rctType % 7)
	i0 := perm % 3
	i1 := (perm + 1 + perm/3) % 3
	i2 := (perm + 2 - perm/3) % 3
	ch := [3][]int32{c0, c1, c2}
	o0, o1, o2 := ch[i0], ch[i1], ch[i2]
	nw := runtime.GOMAXPROCS(0)
	if nw <= 1 || n < 65536 {
		args := inverseRCTArgs{c0: &c0[0], c1: &c1[0], c2: &c2[0], o0: &o0[0], o1: &o1[0], o2: &o2[0], n: int64(n), typ: typ}
		inverseRCTSIMD(&args)
		return nil
	}
	if maxW := n / 32768; nw > maxW {
		nw = maxW
	}
	runWorkerSlots(nw, func(w int) {
		s := w * n / nw
		e := (w + 1) * n / nw
		args := inverseRCTArgs{c0: &c0[s], c1: &c1[s], c2: &c2[s], o0: &o0[s], o1: &o1[s], o2: &o2[s], n: int64(e - s), typ: typ}
		inverseRCTSIMD(&args)
	})
	return nil
}

// inversePalette 使用调色板元通道、隐式颜色与预设增量表将索引通道还原为多通道像素
// 入参: mi 目标Modular图像, tr 调色板变换参数
// 返回: error 元通道缺失或数据截断错误
func inversePalette(mi *modularImage, tr *modularTransform) error {
	if len(mi.channels) < 2 {
		return formatErr("modular", "palette missing meta channel")
	}
	paletteCh := mi.channels[0]
	first := tr.beginC + 1
	if first >= len(mi.channels) {
		return formatErr("modular", "palette target channel out of bounds")
	}
	src := mi.channels[first]
	w, h := src.w, src.h
	nbCol := tr.nbColours
	nbDel := tr.nbDeltas
	palSize := nbCol + nbDel
	if len(src.data) < w*h || paletteCh.w < palSize || paletteCh.h < tr.numC || len(paletteCh.data) < paletteCh.w*tr.numC {
		return formatErr("modular", "palette channel data truncated")
	}
	bps := mi.bitDepth
	if bps < 1 {
		bps = 8
	}
	if bps > 31 {
		bps = 31
	}
	maxVal := (int64(1) << bps) - 1
	clampSingle := nbDel == 0 && tr.dPred == 0 && tr.numC == 1 && nbCol > 0
	expanded := make([]modularChannel, tr.numC)
	nPix := w * h
	if nbDel == 0 && tr.dPred == 0 {
		for c := range tr.numC {
			var d []int32
			if mi.usePool && nPix > 0 {
				b := getModInt32Buf(nPix)
				mi.poolBufs = append(mi.poolBufs, b)
				d = b.data
			} else {
				d = make([]int32, nPix)
			}
			expanded[c] = modularChannel{w: w, h: h, hshift: src.hshift, vshift: src.vshift, decoded: true, data: d}
		}
		if nPix > 0 {
			srcData := src.data[:nPix]
			minIdx := srcData[0]
			maxIdx := srcData[0]
			for _, v := range srcData {
				if v < minIdx {
					minIdx = v
				}
				if v > maxIdx {
					maxIdx = v
				}
			}
			if minIdx >= 0 && int(maxIdx) < nbCol {
				switch tr.numC {
				case 1:
					p0 := paletteCh.data[:nbCol]
					d0 := expanded[0].data
					parallelRows(w, h, func(y0, y1 int) {
						s := y0 * w
						e := y1 * w
						srcSeg := srcData[s:e]
						dst0 := d0[s:e]
						_ = dst0[len(srcSeg)-1]
						for i, idx := range srcSeg {
							dst0[i] = p0[idx]
						}
					})
				case 3:
					pw := paletteCh.w
					p0 := paletteCh.data[0:nbCol]
					p1 := paletteCh.data[pw : pw+nbCol]
					p2 := paletteCh.data[2*pw : 2*pw+nbCol]
					d0, d1, d2 := expanded[0].data, expanded[1].data, expanded[2].data
					parallelRows(w, h, func(y0, y1 int) {
						s := y0 * w
						e := y1 * w
						srcSeg := srcData[s:e]
						o0, o1, o2 := d0[s:e], d1[s:e], d2[s:e]
						_ = o0[len(srcSeg)-1]
						_ = o1[len(srcSeg)-1]
						_ = o2[len(srcSeg)-1]
						for i, idx := range srcSeg {
							o0[i] = p0[idx]
							o1[i] = p1[idx]
							o2[i] = p2[idx]
						}
					})
				case 4:
					pw := paletteCh.w
					p0 := paletteCh.data[0:nbCol]
					p1 := paletteCh.data[pw : pw+nbCol]
					p2 := paletteCh.data[2*pw : 2*pw+nbCol]
					p3 := paletteCh.data[3*pw : 3*pw+nbCol]
					d0, d1, d2, d3 := expanded[0].data, expanded[1].data, expanded[2].data, expanded[3].data
					parallelRows(w, h, func(y0, y1 int) {
						s := y0 * w
						e := y1 * w
						srcSeg := srcData[s:e]
						o0, o1, o2, o3 := d0[s:e], d1[s:e], d2[s:e], d3[s:e]
						_ = o0[len(srcSeg)-1]
						_ = o1[len(srcSeg)-1]
						_ = o2[len(srcSeg)-1]
						_ = o3[len(srcSeg)-1]
						for i, idx := range srcSeg {
							o0[i] = p0[idx]
							o1[i] = p1[idx]
							o2[i] = p2[idx]
							o3[i] = p3[idx]
						}
					})
				default:
					pw := paletteCh.w
					parallelRows(w, h, func(y0, y1 int) {
						s := y0 * w
						e := y1 * w
						srcSeg := srcData[s:e]
						for c := range tr.numC {
							pc := paletteCh.data[c*pw : c*pw+nbCol]
							oc := expanded[c].data[s:e]
							_ = oc[len(srcSeg)-1]
							for i, idx := range srcSeg {
								oc[i] = pc[idx]
							}
						}
					})
				}
			} else if clampSingle {
				p0 := paletteCh.data[:nbCol]
				d0 := expanded[0].data
				maxC := int32(nbCol - 1)
				parallelRows(w, h, func(y0, y1 int) {
					s := y0 * w
					e := y1 * w
					srcSeg := srcData[s:e]
					dst0 := d0[s:e]
					for i, idx := range srcSeg {
						if idx < 0 {
							idx = 0
						} else if idx > maxC {
							idx = maxC
						}
						dst0[i] = p0[idx]
					}
				})
			} else {
				extLen := nbCol + 189
				extLUT := make([][]int32, tr.numC)
				var negLUT [3][143]int32
				for c := range tr.numC {
					lut := make([]int32, extLen)
					copy(lut[:nbCol], paletteCh.data[c*paletteCh.w:c*paletteCh.w+nbCol])
					if c < 3 {
						off := int64(1) << max(0, bps-3)
						for k := range 64 {
							lut[nbCol+k] = int32(int64((k>>(2*c))&3)*maxVal/4 + off)
						}
						for k := range 125 {
							t := k
							for range c {
								t /= 5
							}
							lut[nbCol+64+k] = int32(int64(t%5) * maxVal / 4)
						}
						for k := range 143 {
							v := int64(kDeltaPalette[(k+1)>>1][c])
							if k&1 == 0 {
								v = -v
							}
							if bps > 8 {
								v <<= bps - 8
							}
							negLUT[c][k] = int32(v)
						}
					}
					extLUT[c] = lut
				}
				parallelRows(w, h, func(y0, y1 int) {
					s := y0 * w
					e := y1 * w
					srcSeg := srcData[s:e]
					for c := range tr.numC {
						lut := extLUT[c]
						oc := expanded[c].data[s:e]
						if c < 3 {
							nl := &negLUT[c]
							for i, v := range srcSeg {
								idx := int(v)
								if uint(idx) < uint(extLen) {
									oc[i] = lut[idx]
								} else if idx < 0 {
									oc[i] = nl[(-(int64(idx) + 1))%143]
								} else {
									oc[i] = 0
								}
							}
						} else {
							for i, v := range srcSeg {
								idx := int(v)
								if uint(idx) < uint(nbCol) {
									oc[i] = lut[idx]
								} else {
									oc[i] = 0
								}
							}
						}
					}
				})
			}
		}
		next := make([]modularChannel, 0, len(mi.channels)-2+tr.numC)
		next = append(next, mi.channels[1:first]...)
		next = append(next, expanded...)
		next = append(next, mi.channels[first+1:]...)
		mi.channels = next
		mi.nbMetaChannels = tr.prevNbMeta
		return nil
	}
	for c := range tr.numC {
		var d []int32
		if mi.usePool && w*h > 0 {
			b := getModInt32Buf(w * h)
			mi.poolBufs = append(mi.poolBufs, b)
			d = b.data
		} else {
			d = make([]int32, w*h)
		}
		var wst *wpState
		if tr.dPred == 6 {
			wst = getWPState(mi.wp, w)
		}
		palRow := paletteCh.data[c*paletteCh.w : (c+1)*paletteCh.w]
		for y := range h {
			if wst != nil && y > 0 {
				wst.nextRow()
			}
			rowOff := y * w
			for x := range w {
				idx := int(src.data[rowOff+x])
				if clampSingle {
					if idx < 0 {
						idx = 0
					} else if idx >= nbCol {
						idx = nbCol - 1
					}
				}
				isDelta := idx < nbDel
				var val int64
				if idx >= 0 && idx < palSize {
					val = int64(palRow[idx])
				} else if idx >= palSize {
					k := idx - palSize
					if c < 3 {
						if k < 64 {
							off := int64(1) << max(0, bps-3)
							val = int64((k>>(2*c))&3)*maxVal/4 + off
						} else if k < 64+125 {
							k -= 64
							for range c {
								k /= 5
							}
							val = int64(k%5) * maxVal / 4
						}
					}
				} else if c < 3 {
					k := (-(int64(idx) + 1)) % 143
					val = int64(kDeltaPalette[(k+1)>>1][c])
					if k&1 == 0 {
						val = -val
					}
					if bps > 8 {
						val <<= bps - 8
					}
				}
				if isDelta || wst != nil {
					wv, nv, nwv, nev, nnv, neev, wwv := modNeighbors(d, w, x, y)
					var wpPred int64
					if wst != nil {
						wpPred, _ = wst.predict(x, y, wv, nv, nwv, nev, nnv)
					}
					if isDelta {
						val += modPredict(tr.dPred, wv, nv, nwv, nev, nnv, neev, wwv, wpPred)
					}
				}
				iv := int32(val)
				d[rowOff+x] = iv
				if wst != nil {
					wst.update(x, int64(iv))
				}
			}
		}
		if wst != nil {
			putWPState(wst)
		}
		expanded[c] = modularChannel{w: w, h: h, hshift: src.hshift, vshift: src.vshift, decoded: true, data: d}
	}
	next := make([]modularChannel, 0, len(mi.channels)-2+tr.numC)
	next = append(next, mi.channels[1:first]...)
	next = append(next, expanded...)
	next = append(next, mi.channels[first+1:]...)
	mi.channels = next
	mi.nbMetaChannels = tr.prevNbMeta
	return nil
}

// div12U64 使用定点数魔数乘法精确计算无符号64位整数除以12的商，覆盖[0,2^63)全值域
// 入参: u 非负被除数（小于2^63）
// 返回: uint64 与u/12逐位等价的整数商
func div12U64(u uint64) uint64 {
	hi, _ := bits.Mul64(u, 0xaaaaaaaaaaaaaaab)
	return hi >> 3
}

// squeezeTendency 使用覆盖全int32值域的定点数魔数乘法计算Squeeze小波单调趋势预测修正量
// 入参: a 前一位置样本, b 当前均值样本, c 下一位置均值样本
// 返回: int64 趋势修正值
func squeezeTendency(a, b, c int64) int64 {
	if a >= b && b >= c {
		x := int64(div12U64(uint64(4*a - 3*c - b + 6)))
		if x-(x&1) > 2*(a-b) {
			x = 2*(a-b) + 1
		}
		if x+(x&1) > 2*(b-c) {
			x = 2 * (b - c)
		}
		return x
	}
	if a <= b && b <= c {
		x := -int64(div12U64(uint64(3*c + b - 4*a + 6)))
		if x+(x&1) < 2*(a-b) {
			x = 2*(a-b) - 1
		}
		if x-(x&1) < 2*(b-c) {
			x = 2 * (b - c)
		}
		return x
	}
	return 0
}

// horizISqueezeRowFrom 从指定残差列起始对单行执行消除边界检查且复用nextAvg的64位精确水平逆Squeeze重建
// 入参: r1 均值行切片, r2 残差行切片, ro 目标行切片, w1 均值行宽, w2 残差行宽, startX 起始残差列索引
func horizISqueezeRowFrom(r1, r2, ro []int32, w1, w2, startX int) {
	if w2 == 0 {
		if w1 > 0 {
			ro[0] = r1[0]
		}
		return
	}
	outW := w1 + w2
	_ = r1[w1-1]
	_ = r2[w2-1]
	_ = ro[outW-1]
	if startX == 0 {
		avg := int64(r1[0])
		residu := int64(r2[0])
		if w2 == 1 {
			nextAvg := avg
			if w1 > 1 {
				nextAvg = int64(r1[1])
			}
			diff := residu + squeezeTendency(avg, avg, nextAvg)
			first := avg + diff/2
			ro[0] = int32(first)
			ro[1] = int32(first - diff)
			if w1 > 1 {
				ro[2] = r1[1]
			}
			return
		}
		nextAvg := int64(r1[1])
		diff := residu + squeezeTendency(avg, avg, nextAvg)
		first := avg + diff/2
		left := first - diff
		ro[0] = int32(first)
		ro[1] = int32(left)
		avg = nextAvg
		if m := w2 - 2; m > 0 {
			r1Next := r1[2:w2]
			r2Mid := r2[1 : w2-1]
			roMid := ro[2 : (w2-1)<<1]
			_ = r1Next[m-1]
			_ = r2Mid[m-1]
			_ = roMid[m*2-1]
			for i := range m {
				nextAvg = int64(r1Next[i])
				diff = int64(r2Mid[i]) + squeezeTendency(left, avg, nextAvg)
				first = avg + diff/2
				left = first - diff
				roMid[i<<1] = int32(first)
				roMid[(i<<1)+1] = int32(left)
				avg = nextAvg
			}
		}
		last := w2 - 1
		nextAvg = avg
		if w1 > w2 {
			nextAvg = int64(r1[w2])
		}
		diff = int64(r2[last]) + squeezeTendency(left, avg, nextAvg)
		first = avg + diff/2
		ro[last<<1] = int32(first)
		ro[(last<<1)+1] = int32(first - diff)
		if w1 > w2 {
			ro[w2<<1] = r1[w2]
		}
		return
	}
	if startX < w2 {
		left := int64(ro[(startX<<1)-1])
		avg := int64(r1[startX])
		if endMid := w2 - 1; startX < endMid {
			m := endMid - startX
			r1Next := r1[startX+1 : w2]
			r2Mid := r2[startX:endMid]
			roMid := ro[startX<<1 : endMid<<1]
			_ = r1Next[m-1]
			_ = r2Mid[m-1]
			_ = roMid[m*2-1]
			for i := range m {
				nextAvg := int64(r1Next[i])
				diff := int64(r2Mid[i]) + squeezeTendency(left, avg, nextAvg)
				first := avg + diff/2
				left = first - diff
				roMid[i<<1] = int32(first)
				roMid[(i<<1)+1] = int32(left)
				avg = nextAvg
			}
		}
		last := w2 - 1
		nextAvg := avg
		if w1 > w2 {
			nextAvg = int64(r1[w2])
		}
		diff := int64(r2[last]) + squeezeTendency(left, avg, nextAvg)
		first := avg + diff/2
		ro[last<<1] = int32(first)
		ro[(last<<1)+1] = int32(first - diff)
	}
	if w1 > w2 {
		ro[w2<<1] = r1[w2]
	}
}

// horizISqueezeInto 使用多核行分片与8行并行SIMD内核将水平均值与残差通道合成为两倍宽度原始通道并写入预分配缓冲
// 入参: in1 低频均值通道, in2 水平高频残差通道, out 预分配目标像素切片
// 返回: modularChannel 逆变换还原后的通道
func horizISqueezeInto(in1, in2 modularChannel, out []int32) modularChannel {
	w1, w2, h := in1.w, in2.w, in1.h
	outW := w1 + w2
	d1, d2 := in1.data, in2.data
	parallelRows(outW, h, func(y0, y1 int) {
		y := y0
		if w2 >= 8 && w1 >= 9 {
			for ; y+8 <= y1; y += 8 {
				args := horizISqueezeRowsArgs{
					r1: &d1[y*w1],
					r2: &d2[y*w2],
					ro: &out[y*outW],
					w1: int64(w1),
					w2: int64(w2),
				}
				done := horizISqueeze8RowsSIMD(&args)
				if done < w2 || w1 > w2 {
					for k := range 8 {
						ry := y + k
						horizISqueezeRowFrom(d1[ry*w1:(ry+1)*w1], d2[ry*w2:(ry+1)*w2], out[ry*outW:(ry+1)*outW], w1, w2, done)
					}
				}
			}
		}
		for ; y < y1; y++ {
			horizISqueezeRowFrom(d1[y*w1:(y+1)*w1], d2[y*w2:(y+1)*w2], out[y*outW:(y+1)*outW], w1, w2, 0)
		}
	})
	hs := in1.hshift
	if hs > 0 {
		hs--
	}
	return modularChannel{w: outW, h: h, hshift: hs, vshift: in1.vshift, decoded: true, data: out}
}

// vertISqueezeStrip 对指定列区间[x0,x1)按行序调用SIMD内核执行垂直逆Squeeze重建
// 入参: d1 均值平面数据, d2 残差平面数据, out 目标平面数据, w 通道宽度, h1 均值高度, h2 残差高度, x0 起始列, x1 结束列（不含）
func vertISqueezeStrip(d1, d2, out []int32, w, h1, h2, x0, x1 int) {
	cnt := int64(x1 - x0)
	if cnt <= 0 {
		return
	}
	r1Next0 := &d1[x0]
	if h1 > 1 {
		r1Next0 = &d1[w+x0]
	}
	a0 := vertISqueezeRowArgs{
		r1:     &d1[x0],
		r2:     &d2[x0],
		r1Next: r1Next0,
		roTop:  &d1[x0],
		ro0:    &out[x0],
		ro1:    &out[w+x0],
		n:      cnt,
	}
	vertISqueezeRowSIMD(&a0)
	for y := 1; y < h2-1; y++ {
		off := y*w + x0
		args := vertISqueezeRowArgs{
			r1:     &d1[off],
			r2:     &d2[off],
			r1Next: &d1[(y+1)*w+x0],
			roTop:  &out[(2*y-1)*w+x0],
			ro0:    &out[(2*y)*w+x0],
			ro1:    &out[(2*y+1)*w+x0],
			n:      cnt,
		}
		vertISqueezeRowSIMD(&args)
	}
	if h2 > 1 {
		last := h2 - 1
		off := last*w + x0
		r1NextLast := &d1[off]
		if h1 > h2 {
			r1NextLast = &d1[h2*w+x0]
		}
		args := vertISqueezeRowArgs{
			r1:     &d1[off],
			r2:     &d2[off],
			r1Next: r1NextLast,
			roTop:  &out[(2*last-1)*w+x0],
			ro0:    &out[(2*last)*w+x0],
			ro1:    &out[(2*last+1)*w+x0],
			n:      cnt,
		}
		vertISqueezeRowSIMD(&args)
	}
}

// vertISqueezeInto 使用SIMD与对齐64像素列块多核并行将垂直均值与残差通道合成为两倍高度原始通道
// 入参: in1 低频均值通道, in2 垂直高频残差通道, out 预分配目标像素切片
// 返回: modularChannel 逆变换还原后的通道
func vertISqueezeInto(in1, in2 modularChannel, out []int32) modularChannel {
	w, h1, h2 := in1.w, in1.h, in2.h
	outH := h1 + h2
	if w > 0 && h2 > 0 {
		d1, d2 := in1.data, in2.data
		nw := runtime.GOMAXPROCS(0)
		if nw <= 1 || w*h2 < 65536 || w < 128 {
			vertISqueezeStrip(d1, d2, out, w, h1, h2, 0, w)
		} else {
			blocks := (w + 63) / 64
			if nw > blocks {
				nw = blocks
			}
			if maxW := (w * h2) / 32768; nw > maxW {
				nw = maxW
			}
			if nw <= 1 {
				vertISqueezeStrip(d1, d2, out, w, h1, h2, 0, w)
			} else {
				runWorkerSlots(nw, func(i int) {
					x0 := (i * blocks / nw) * 64
					x1 := min(((i+1)*blocks/nw)*64, w)
					vertISqueezeStrip(d1, d2, out, w, h1, h2, x0, x1)
				})
			}
		}
	}
	if h1 > h2 {
		copy(out[(2*h2)*w:(2*h2+1)*w], in1.data[h2*w:(h2+1)*w])
	}
	vs := in1.vshift
	if vs > 0 {
		vs--
	}
	return modularChannel{w: w, h: outH, hshift: in1.hshift, vshift: vs, decoded: true, data: out}
}

// inverseSqueezeReduced 按逆序执行Squeeze水平与垂直逆变换，通过双缓冲Ping-Pong池复用消除全部中间级大内存分配
// 入参: mi 目标Modular图像, tr Squeeze变换参数, minShift 目标最小缩减移位（0表示完整逆变换）
// 返回: error 通道索引越界或尺寸不匹配错误
func inverseSqueezeReduced(mi *modularImage, tr *modularTransform, minShift int) error {
	initN := len(mi.channels)
	simIDs := make([]int, initN)
	simHS := make([]int, initN)
	simVS := make([]int, initN)
	lastSeq := make([]int, initN)
	for idx := range initN {
		simIDs[idx] = idx
		simHS[idx] = mi.channels[idx].hshift
		simVS[idx] = mi.channels[idx].vshift
		lastSeq[idx] = -1
	}
	seq := 0
	for i := len(tr.sp) - 1; i >= 0; i-- {
		p := tr.sp[i]
		begin := p.beginC
		end := begin + p.numC - 1
		r := len(simIDs) + begin - end - 1
		if p.inPlace {
			r = end + 1
		}
		for c := begin; c <= end; c++ {
			if c < 0 || c >= len(simIDs) || r < 0 || r >= len(simIDs) || c == r {
				return formatErr("modular", "inverse squeeze index out of bounds")
			}
			skipStep := false
			if minShift > 0 {
				if p.horizontal && simHS[c] <= minShift {
					skipStep = true
				} else if !p.horizontal && simVS[c] <= minShift {
					skipStep = true
				}
			}
			if !skipStep {
				lastSeq[simIDs[c]] = seq
				if p.horizontal && simHS[c] > 0 {
					simHS[c]--
				} else if !p.horizontal && simVS[c] > 0 {
					simVS[c]--
				}
			}
			simIDs = append(simIDs[:r], simIDs[r+1:]...)
			simHS = append(simHS[:r], simHS[r+1:]...)
			simVS = append(simVS[:r], simVS[r+1:]...)
			seq++
		}
	}
	curIDs := make([]int, initN)
	poolTags := make([]*int32Buf, initN)
	for idx := range initN {
		curIDs[idx] = idx
	}
	defer func() {
		for _, b := range poolTags {
			if b != nil {
				putModInt32Buf(b)
			}
		}
	}()
	stepSeq := 0
	for i := len(tr.sp) - 1; i >= 0; i-- {
		p := tr.sp[i]
		begin := p.beginC
		end := begin + p.numC - 1
		r := len(mi.channels) + begin - end - 1
		if p.inPlace {
			r = end + 1
		}
		for c := begin; c <= end; c++ {
			if c < 0 || c >= len(mi.channels) || r < 0 || r >= len(mi.channels) || c == r {
				return formatErr("modular", "inverse squeeze index out of bounds")
			}
			in1 := mi.channels[c]
			in2 := mi.channels[r]
			skipStep := false
			if minShift > 0 {
				if p.horizontal && in1.hshift <= minShift {
					skipStep = true
				} else if !p.horizontal && in1.vshift <= minShift {
					skipStep = true
				}
			}
			oldPoolC := poolTags[c]
			oldPoolR := poolTags[r]
			if !skipStep {
				if len(in1.data) < in1.w*in1.h || len(in2.data) < in2.w*in2.h {
					return formatErr("modular", "inverse squeeze channel data truncated")
				}
				isFinal := stepSeq == lastSeq[curIDs[c]]
				if p.horizontal {
					if in1.h != in2.h || in1.w < in2.w || in1.w-in2.w > 1 {
						return formatErr("modular", "inverse horizontal squeeze dimensions mismatch")
					}
					outN := (in1.w + in2.w) * in1.h
					if isFinal {
						var outData []int32
						if mi.usePool && outN > 0 {
							ob := getModInt32Buf(outN)
							mi.poolBufs = append(mi.poolBufs, ob)
							outData = ob.data
						} else {
							outData = make([]int32, outN)
						}
						mi.channels[c] = horizISqueezeInto(in1, in2, outData)
						poolTags[c] = nil
					} else {
						ob := getModInt32Buf(outN)
						mi.channels[c] = horizISqueezeInto(in1, in2, ob.data)
						poolTags[c] = ob
					}
				} else {
					if in1.w != in2.w || in1.h < in2.h || in1.h-in2.h > 1 {
						return formatErr("modular", "inverse vertical squeeze dimensions mismatch")
					}
					outN := in1.w * (in1.h + in2.h)
					if isFinal {
						var outData []int32
						if mi.usePool && outN > 0 {
							ob := getModInt32Buf(outN)
							mi.poolBufs = append(mi.poolBufs, ob)
							outData = ob.data
						} else {
							outData = make([]int32, outN)
						}
						mi.channels[c] = vertISqueezeInto(in1, in2, outData)
						poolTags[c] = nil
					} else {
						ob := getModInt32Buf(outN)
						mi.channels[c] = vertISqueezeInto(in1, in2, ob.data)
						poolTags[c] = ob
					}
				}
				if oldPoolC != nil {
					putModInt32Buf(oldPoolC)
				}
			}
			if oldPoolR != nil {
				putModInt32Buf(oldPoolR)
			}
			mi.channels = append(mi.channels[:r], mi.channels[r+1:]...)
			curIDs = append(curIDs[:r], curIDs[r+1:]...)
			poolTags = append(poolTags[:r], poolTags[r+1:]...)
			stepSeq++
		}
	}
	mi.nbMetaChannels = tr.prevNbMeta
	return nil
}

// initGlobalModularImage 根据码流头与帧头初始化帧级全局Modular图像通道布局
// 入参: hdr 码流头, fh 帧头
// 返回: *modularImage 初始化完成的全局Modular图像
func initGlobalModularImage(hdr *codestreamHeader, fh *frameHeader) *modularImage {
	w, h := fh.codedSize()
	var channels []modularChannel
	if fh.encoding == EncodingModular {
		if !fh.doYCbCr && !hdr.xybEncoded && hdr.colorEncoding.ColorSpace == ColorSpaceGray {
			channels = append(channels, modularChannel{w: w, h: h})
		} else {
			yHS, yVS, _ := computeVarDCTChannelShifts(fh)
			for c := range 3 {
				hs, vs := yHS[c], yVS[c]
				cw := (w + (1 << hs) - 1) >> hs
				ch := (h + (1 << vs) - 1) >> vs
				channels = append(channels, modularChannel{w: cw, h: ch, hshift: hs, vshift: vs})
			}
		}
	}
	mainUpShift := bits.TrailingZeros32(fh.upsampling)
	for i, ec := range hdr.extraChannels {
		ecUp := uint32(1)
		if i < len(fh.ecUpsampling) && fh.ecUpsampling[i] > 0 {
			ecUp = fh.ecUpsampling[i]
		}
		ecShift := bits.TrailingZeros32(ecUp) + int(ec.DimShift)
		if fh.lfLevel > 0 {
			ecShift += 3 * int(fh.lfLevel)
		}
		ew := (int(fh.width) + (1 << ecShift) - 1) >> ecShift
		eh := (int(fh.height) + (1 << ecShift) - 1) >> ecShift
		relShift := max(0, bits.TrailingZeros32(ecUp)+int(ec.DimShift)-mainUpShift)
		channels = append(channels, modularChannel{w: ew, h: eh, hshift: relShift, vshift: relShift})
	}
	return &modularImage{
		channels: channels,
		wp:       defaultWPParams(),
		bitDepth: int(hdr.bitDepth.BitsPerSample),
	}
}

// decodeModularLFGroupCtx 在上下文取消控制下解码单个低频分组对应的下采样Modular子通道并写回全局Modular图像
// 入参: ctx 用于取消控制的上下文, br 源位读取器, gmod 全局Modular图像, globalTree 全局元自适应决策树, fh 帧头, lfGroupIdx 当前低频分组索引, numLFGroups 低频分组总数
// 返回: error 取消或解码错误
func decodeModularLFGroupCtx(ctx context.Context, br *bitReader, gmod *modularImage, globalTree *maTree, fh *frameHeader, lfGroupIdx, numLFGroups int) error {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return err
	}
	w, h := fh.codedSize()
	lfgd := fh.groupDim() * 8
	lfx := (w + lfgd - 1) / lfgd
	gx := lfGroupIdx % lfx
	gy := lfGroupIdx / lfx
	x0 := gx * lfgd
	y0 := gy * lfgd
	gw := min(lfgd, w-x0)
	gh := min(lfgd, h-y0)
	var subChans []modularChannel
	var origIdxs []int
	var oxs, oys []int
	for i := gmod.nbMetaChannels; i < len(gmod.channels); i++ {
		ch := &gmod.channels[i]
		if ch.decoded || ch.hshift < 3 || ch.vshift < 3 || ch.hshift > 30 || ch.vshift > 30 {
			continue
		}
		if (lfgd>>ch.hshift) <= 0 || (lfgd>>ch.vshift) <= 0 {
			continue
		}
		cx := x0 >> ch.hshift
		cy := y0 >> ch.vshift
		cw := min((gw+(1<<ch.hshift)-1)>>ch.hshift, ch.w-cx)
		chh := min((gh+(1<<ch.vshift)-1)>>ch.vshift, ch.h-cy)
		if cw <= 0 || chh <= 0 {
			continue
		}
		subChans = append(subChans, modularChannel{w: cw, h: chh, hshift: ch.hshift, vshift: ch.vshift})
		origIdxs = append(origIdxs, i)
		oxs = append(oxs, cx)
		oys = append(oys, cy)
	}
	if len(subChans) == 0 {
		return nil
	}
	sub := &modularImage{channels: subChans, wp: defaultWPParams(), bitDepth: gmod.bitDepth, usePool: true}
	defer sub.releasePoolBufs()
	streamIdx := 1 + numLFGroups + lfGroupIdx
	if err := decodeModularSubstreamCtx(ctx, br, sub, globalTree, streamIdx, 0, true); err != nil {
		return err
	}
	if len(sub.channels) != len(origIdxs) {
		return formatErr("modular", "LF group decoded channel count mismatch")
	}
	for k, origIdx := range origIdxs {
		dst := &gmod.channels[origIdx]
		if dst.data == nil {
			allocModularChannel(gmod, dst, true)
		}
		src := &sub.channels[k]
		cx, cy := oxs[k], oys[k]
		if len(src.data) < src.w*src.h || cx < 0 || cy < 0 || cx+src.w > dst.w || cy+src.h > dst.h {
			return formatErr("modular", "LF group decoded channel bounds mismatch")
		}
		for y := range src.h {
			copy(dst.data[(cy+y)*dst.w+cx:(cy+y)*dst.w+cx+src.w], src.data[y*src.w:(y+1)*src.w])
		}
	}
	return nil
}

// passShiftRange 计算指定渐进Pass负责解码的Modular通道下采样移位区间
// 入参: passes 帧渐进Pass配置, passIdx 当前Pass索引
// 返回: int 最小移位下界（含）, int 最大移位上界（不含）
func passShiftRange(passes PassesInfo, passIdx int) (minShift, maxShift int) {
	maxShift = 3
	for p := 0; p <= passIdx; p++ {
		if p > 0 {
			maxShift = minShift
		}
		found := false
		for n := range int(passes.NumDS) {
			if int(passes.LastPass[n]) == p {
				minShift = bits.TrailingZeros32(passes.Downsample[n])
				found = true
			}
		}
		if !found {
			minShift = maxShift
		}
		if p == int(passes.NumPasses)-1 {
			minShift = 0
		}
	}
	return minShift, maxShift
}

// requiredPassesForModular 计算解码目标缩减层级所需保留的最小Modular高频Pass数，确保非残差原始通道与必要残差不被跳过
// 入参: fh 当前帧头, gmod 全局Modular图像, minShift 目标最小Squeeze移位（0表示保留全部通道，大于0时允许跳过更低移位残差）
// 返回: int 覆盖所有必需通道所需的最小Pass数量
func requiredPassesForModular(fh *frameHeader, gmod *modularImage, minShift int) int {
	if gmod == nil || fh == nil || fh.passes.NumPasses == 0 {
		return 0
	}
	numPasses := int(fh.passes.NumPasses)
	need := 0
	for i := gmod.nbMetaChannels; i < len(gmod.channels); i++ {
		ch := &gmod.channels[i]
		if ch.decoded || ch.hshift > 30 || ch.vshift > 30 {
			continue
		}
		if ch.hshift >= 3 && ch.vshift >= 3 {
			continue
		}
		ms := min(ch.hshift, ch.vshift)
		if ch.isResidual && minShift > 0 && ch.resShift <= minShift {
			continue
		}
		for p := range numPasses {
			minS, maxS := passShiftRange(fh.passes, p)
			if ms >= minS && ms < maxS {
				if p+1 > need {
					need = p + 1
				}
				break
			}
		}
	}
	return need
}

// decodeModularGroupCtx 在上下文取消控制下解码指定Pass与分组内的Modular子通道并写回全局Modular图像
// 入参: ctx 用于取消控制的上下文, br 源位读取器, gmod 全局Modular图像, globalTree 全局元自适应决策树, fh 帧头, passIdx 当前Pass索引, groupIdx 分组索引, numGroups 分组总数, numLFGroups 低频分组总数
// 返回: error 取消或解码错误
func decodeModularGroupCtx(ctx context.Context, br *bitReader, gmod *modularImage, globalTree *maTree, fh *frameHeader, passIdx, groupIdx, numGroups, numLFGroups int) error {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return err
	}
	minShift, maxShift := passShiftRange(fh.passes, passIdx)
	if minShift >= maxShift {
		return nil
	}
	w, h := fh.codedSize()
	gd := fh.groupDim()
	gxCount := (w + gd - 1) / gd
	gx := groupIdx % gxCount
	gy := groupIdx / gxCount
	x0 := gx * gd
	y0 := gy * gd
	gw := min(gd, w-x0)
	gh := min(gd, h-y0)
	var subChans []modularChannel
	var origIdxs []int
	var oxs, oys []int
	for i := gmod.nbMetaChannels; i < len(gmod.channels); i++ {
		ch := &gmod.channels[i]
		if ch.decoded || ch.hshift > 30 || ch.vshift > 30 {
			continue
		}
		if ch.hshift >= 3 && ch.vshift >= 3 {
			continue
		}
		ms := min(ch.hshift, ch.vshift)
		if ms < minShift || ms >= maxShift {
			continue
		}
		if (gd>>ch.hshift) <= 0 || (gd>>ch.vshift) <= 0 {
			continue
		}
		cx := x0 >> ch.hshift
		cy := y0 >> ch.vshift
		cw := min((gw+(1<<ch.hshift)-1)>>ch.hshift, ch.w-cx)
		chh := min((gh+(1<<ch.vshift)-1)>>ch.vshift, ch.h-cy)
		if cw <= 0 || chh <= 0 {
			continue
		}
		subChans = append(subChans, modularChannel{w: cw, h: chh, hshift: ch.hshift, vshift: ch.vshift})
		origIdxs = append(origIdxs, i)
		oxs = append(oxs, cx)
		oys = append(oys, cy)
	}
	if len(subChans) == 0 {
		return nil
	}
	sub := &modularImage{channels: subChans, wp: defaultWPParams(), bitDepth: gmod.bitDepth, usePool: true}
	defer sub.releasePoolBufs()
	streamIdx := 1 + 3*numLFGroups + 17 + numGroups*passIdx + groupIdx
	if err := decodeModularSubstreamCtx(ctx, br, sub, globalTree, streamIdx, 0, true); err != nil {
		return err
	}
	if len(sub.channels) != len(origIdxs) {
		return formatErr("modular", "group decoded channel count mismatch")
	}
	for k, origIdx := range origIdxs {
		dst := &gmod.channels[origIdx]
		if dst.data == nil {
			allocModularChannel(gmod, dst, true)
		}
		src := &sub.channels[k]
		cx, cy := oxs[k], oys[k]
		if len(src.data) < src.w*src.h || cx < 0 || cy < 0 || cx+src.w > dst.w || cy+src.h > dst.h {
			return formatErr("modular", "group decoded channel bounds mismatch")
		}
		for y := range src.h {
			copy(dst.data[(cy+y)*dst.w+cx:(cy+y)*dst.w+cx+src.w], src.data[y*src.w:(y+1)*src.w])
		}
	}
	return nil
}

// packModular8BitSRGBOrientedStrip 对源行区间[y0,y1)执行单趟EXIF方向变换并直接钳制打包为8位NRGBA或预乘RGBA字节
// 入参: pix 目标交错像素缓冲, dstW 目标图像宽度, w 源宽度, h 源高度, y0 起始源行, y1 结束源行（不含）, rInt 红色整数平面, gInt 绿色整数平面, bInt 蓝色整数平面, aInt 可选Alpha整数平面, premul 是否执行预乘钳制, ori 目标方向枚举
func packModular8BitSRGBOrientedStrip(pix []byte, dstW, w, h, y0, y1 int, rInt, gInt, bInt, aInt []int32, premul bool, ori Orientation) {
	writePix := func(si, di int) {
		o := di * 4
		if aInt != nil {
			av := clampInt32ToU8(aInt[si])
			if premul {
				pix[o] = min(clampInt32ToU8(rInt[si]), av)
				pix[o+1] = min(clampInt32ToU8(gInt[si]), av)
				pix[o+2] = min(clampInt32ToU8(bInt[si]), av)
				pix[o+3] = av
				return
			}
			pix[o] = clampInt32ToU8(rInt[si])
			pix[o+1] = clampInt32ToU8(gInt[si])
			pix[o+2] = clampInt32ToU8(bInt[si])
			pix[o+3] = av
			return
		}
		pix[o] = clampInt32ToU8(rInt[si])
		pix[o+1] = clampInt32ToU8(gInt[si])
		pix[o+2] = clampInt32ToU8(bInt[si])
		pix[o+3] = 255
	}
	switch ori {
	case OrientationFlipHorizontal:
		for y := y0; y < y1; y++ {
			sRow := y * w
			dRow := y * dstW
			for x := range w {
				writePix(sRow+x, dRow+w-1-x)
			}
		}
	case OrientationRotate180:
		for y := y0; y < y1; y++ {
			sRow := y * w
			dRow := (h - 1 - y) * dstW
			for x := range w {
				writePix(sRow+x, dRow+w-1-x)
			}
		}
	case OrientationTranspose:
		const tile = 32
		for by := y0; by < y1; by += tile {
			ey := min(by+tile, y1)
			for bx := 0; bx < w; bx += tile {
				ex := min(bx+tile, w)
				for y := by; y < ey; y++ {
					sRow := y * w
					for x := bx; x < ex; x++ {
						writePix(sRow+x, x*dstW+y)
					}
				}
			}
		}
	case OrientationRotate90CW:
		const tile = 32
		for by := y0; by < y1; by += tile {
			ey := min(by+tile, y1)
			for bx := 0; bx < w; bx += tile {
				ex := min(bx+tile, w)
				for y := by; y < ey; y++ {
					sRow := y * w
					dx := h - 1 - y
					for x := bx; x < ex; x++ {
						writePix(sRow+x, x*dstW+dx)
					}
				}
			}
		}
	case OrientationAntiTranspose:
		const tile = 32
		for by := y0; by < y1; by += tile {
			ey := min(by+tile, y1)
			for bx := 0; bx < w; bx += tile {
				ex := min(bx+tile, w)
				for y := by; y < ey; y++ {
					sRow := y * w
					dx := h - 1 - y
					for x := bx; x < ex; x++ {
						writePix(sRow+x, (w-1-x)*dstW+dx)
					}
				}
			}
		}
	case OrientationRotate90CCW:
		const tile = 32
		for by := y0; by < y1; by += tile {
			ey := min(by+tile, y1)
			for bx := 0; bx < w; bx += tile {
				ex := min(bx+tile, w)
				for y := by; y < ey; y++ {
					sRow := y * w
					for x := bx; x < ex; x++ {
						writePix(sRow+x, (w-1-x)*dstW+y)
					}
				}
			}
		}
	}
}

// packModular8BitSRGBImage 将无损8位sRGB Modular整数通道直接打包为标准库NRGBA或RGBA图像，跳过全部中间float32平面与旋转缓冲
// 入参: w 源宽度, h 源高度, rInt 红色整数平面, gInt 绿色整数平面, bInt 蓝色整数平面, aInt 可选Alpha整数平面, premul 是否为关联预乘Alpha, ori 目标EXIF方向
// 返回: image.Image 打包完成的标准库NRGBA或RGBA图像
func packModular8BitSRGBImage(w, h int, rInt, gInt, bInt, aInt []int32, premul bool, ori Orientation) image.Image {
	dstW, dstH := w, h
	if ori >= OrientationTranspose && ori <= OrientationRotate90CCW {
		dstW, dstH = h, w
	}
	rect := image.Rect(0, 0, dstW, dstH)
	var img image.Image
	var pix []byte
	var pm int64
	if premul && aInt != nil {
		ri := image.NewRGBA(rect)
		img, pix, pm = ri, ri.Pix, 1
	} else {
		ni := image.NewNRGBA(rect)
		img, pix = ni, ni.Pix
	}
	if w <= 0 || h <= 0 {
		return img
	}
	if ori <= OrientationIdentity || ori > OrientationRotate90CCW {
		parallelRows(w, h, func(y0, y1 int) {
			p0 := y0 * w
			cnt := (y1 - y0) * w
			var aPtr *int32
			if aInt != nil {
				aPtr = &aInt[p0]
			}
			pa := packInt32RowArgs{r: &rInt[p0], g: &gInt[p0], b: &bInt[p0], a: aPtr, dst: &pix[p0*4], n: int64(cnt), premul: pm}
			packInt32ToNRGBA8SIMD(&pa)
		})
		return img
	}
	if ori == OrientationFlipVertical {
		parallelRows(w, h, func(y0, y1 int) {
			for y := y0; y < y1; y++ {
				sOff := y * w
				dOff := (h - 1 - y) * w * 4
				var aPtr *int32
				if aInt != nil {
					aPtr = &aInt[sOff]
				}
				pa := packInt32RowArgs{r: &rInt[sOff], g: &gInt[sOff], b: &bInt[sOff], a: aPtr, dst: &pix[dOff], n: int64(w), premul: pm}
				packInt32ToNRGBA8SIMD(&pa)
			}
		})
		return img
	}
	parallelRows(w, h, func(y0, y1 int) {
		packModular8BitSRGBOrientedStrip(pix, dstW, w, h, y0, y1, rInt, gInt, bInt, aInt, premul && aInt != nil, ori)
	})
	return img
}

// modularIntToFloat 按通道位深将Modular解码得到的整数样本转换为float32值
// 入参: val Modular通道整数样本, bd 通道位深描述
// 返回: float32 转换后的单精度浮点样本
func modularIntToFloat(val int32, bd BitDepth) float32 {
	if !bd.FloatSample {
		if bd.BitsPerSample == 0 || bd.BitsPerSample > 32 {
			return 0
		}
		if bd.BitsPerSample == 32 {
			return float32(float64(uint32(val)) / 4294967295.0)
		}
		denom := float64((uint64(1) << bd.BitsPerSample) - 1)
		return float32(float64(val) / denom)
	}
	bps := bd.BitsPerSample
	expBits := bd.ExpBits
	if expBits < 2 || expBits > 8 || bps <= expBits+1 || bps > 32 || bps-expBits-1 > 23 {
		return 0
	}
	mantBits := bps - expBits - 1
	u := uint32(val)
	if bps == 32 && expBits == 8 {
		return math.Float32frombits(u)
	}
	if bps == 16 && expBits == 5 {
		if (u >> 16) == 0 {
			return f16ToF32(uint16(u))
		}
		return math.Float32frombits(math.Float32bits(f16ToF32(uint16(u))) | (1 << 31))
	}
	sign := uint32(0)
	if (u >> (bps - 1)) != 0 {
		sign = 1
	}
	expMask := (uint32(1) << expBits) - 1
	mantMask := (uint32(1) << mantBits) - 1
	exp := (u >> mantBits) & expMask
	mant := u & mantMask
	bias := int((uint32(1) << (expBits - 1)) - 1)
	if exp == 0 {
		if mant == 0 {
			return math.Float32frombits(sign << 31)
		}
		if expBits == 8 {
			return math.Float32frombits((sign << 31) | (mant << (23 - mantBits)))
		}
		e := 1 - bias
		for (mant & (1 << mantBits)) == 0 {
			mant <<= 1
			e--
		}
		mant &= mantMask
		f32Exp := uint32(e + 127)
		f32Mant := mant << (23 - mantBits)
		return math.Float32frombits((sign << 31) | (f32Exp << 23) | f32Mant)
	}
	if exp == expMask {
		return math.Float32frombits((sign << 31) | (0xff << 23) | (mant << (23 - mantBits)))
	}
	f32Exp := uint32(int(exp) - bias + 127)
	f32Mant := mant << (23 - mantBits)
	return math.Float32frombits((sign << 31) | (f32Exp << 23) | f32Mant)
}

// floatToModularInt 按通道位深将float32样本量化或位重编码为Modular整数样本
// 入参: v 单精度浮点样本, bd 通道位深描述
// 返回: int32 转换后的Modular整数样本
func floatToModularInt(v float32, bd BitDepth) int32 {
	if !bd.FloatSample {
		if bd.BitsPerSample == 0 || bd.BitsPerSample > 32 {
			return 0
		}
		maxV := float64((uint64(1) << bd.BitsPerSample) - 1)
		f := float64(v) * maxV
		if math.IsNaN(f) || f < 0 {
			f = 0
		}
		if f > maxV {
			f = maxV
		}
		return int32(uint32(f + 0.5))
	}
	bps := bd.BitsPerSample
	expBits := bd.ExpBits
	if expBits < 2 || expBits > 8 || bps <= expBits+1 || bps > 32 || bps-expBits-1 > 23 {
		return 0
	}
	if bps == 32 && expBits == 8 {
		return int32(math.Float32bits(v))
	}
	if bps == 16 && expBits == 5 {
		return int32(f32ToF16IEEE(v))
	}
	mantBits := bps - expBits - 1
	u := math.Float32bits(v)
	sign := (u >> 31) & 1
	f32Exp := int((u >> 23) & 0xff)
	f32Mant := u & 0x7fffff
	expMask := (uint32(1) << expBits) - 1
	mantMask := (uint32(1) << mantBits) - 1
	bias := int((uint32(1) << (expBits - 1)) - 1)
	shift := uint(23 - mantBits)
	roundEven := func(val uint32, rShift uint) uint32 {
		if rShift == 0 {
			return val
		}
		if rShift >= 32 {
			return 0
		}
		q := val >> rShift
		remMask := (uint32(1) << rShift) - 1
		rem := val & remMask
		half := uint32(1) << (rShift - 1)
		if rem > half || (rem == half && (q&1) != 0) {
			q++
		}
		return q
	}
	if f32Exp == 0 {
		if expBits == 8 && f32Mant != 0 {
			return int32((sign << (bps - 1)) | roundEven(f32Mant, shift))
		}
		return int32(sign << (bps - 1))
	}
	if f32Exp == 0xff {
		if f32Mant != 0 {
			m := f32Mant >> shift
			if m == 0 {
				m = 1
			}
			return int32((sign << (bps - 1)) | (expMask << mantBits) | m)
		}
		return int32((sign << (bps - 1)) | (expMask << mantBits))
	}
	e := f32Exp - 127 + bias
	if e >= int(expMask) {
		return int32((sign << (bps - 1)) | (expMask << mantBits))
	}
	if e <= 0 {
		fullMant := (uint32(1) << 23) | f32Mant
		rShift := uint(1-e) + shift
		subMant := roundEven(fullMant, rShift)
		if subMant > mantMask {
			return int32((sign << (bps - 1)) | (uint32(1) << mantBits))
		}
		return int32((sign << (bps - 1)) | subMant)
	}
	m := roundEven(f32Mant, shift)
	if m > mantMask {
		m = 0
		e++
		if e >= int(expMask) {
			return int32((sign << (bps - 1)) | (expMask << mantBits))
		}
	}
	return int32((sign << (bps - 1)) | (uint32(e) << mantBits) | m)
}

// forwardRCT 对三通道执行指定编号的JXL可逆颜色正变换（0至41）
// 入参: r 首个通道样本, g 第二通道样本, b 第三通道样本, rctType RCT变换编号（0至41）
// 返回: []int32 变换后的第0通道, []int32 变换后的第1通道, []int32 变换后的第2通道
func forwardRCT(r, g, b []int32, rctType int) ([]int32, []int32, []int32) {
	n := len(r)
	c0 := make([]int32, n)
	c1 := make([]int32, n)
	c2 := make([]int32, n)
	if rctType <= 0 || rctType >= 42 {
		copy(c0, r)
		copy(c1, g)
		copy(c2, b)
		return c0, c1, c2
	}
	perm := rctType / 7
	typ := rctType % 7
	in := [3][]int32{r, g, b}
	p0 := in[perm%3]
	p1 := in[(perm+1+perm/3)%3]
	p2 := in[(perm+2-perm/3)%3]
	if n == 0 {
		return c0, c1, c2
	}
	_ = p0[n-1]
	_ = p1[n-1]
	_ = p2[n-1]
	_ = c0[n-1]
	_ = c1[n-1]
	_ = c2[n-1]
	switch typ {
	case 0:
		copy(c0, p0)
		copy(c1, p1)
		copy(c2, p2)
	case 1:
		for i := range n {
			d := int64(p0[i])
			c0[i] = int32(d)
			c1[i] = p1[i]
			c2[i] = int32(int64(p2[i]) - d)
		}
	case 2:
		for i := range n {
			d := int64(p0[i])
			c0[i] = int32(d)
			c1[i] = int32(int64(p1[i]) - d)
			c2[i] = p2[i]
		}
	case 3:
		for i := range n {
			d := int64(p0[i])
			c0[i] = int32(d)
			c1[i] = int32(int64(p1[i]) - d)
			c2[i] = int32(int64(p2[i]) - d)
		}
	case 4:
		for i := range n {
			d := int64(p0[i])
			f := int64(p2[i])
			c0[i] = int32(d)
			c1[i] = int32(int64(p1[i]) - ((d + f) >> 1))
			c2[i] = int32(f)
		}
	case 5:
		for i := range n {
			d := int64(p0[i])
			f := int64(p2[i])
			c0[i] = int32(d)
			c1[i] = int32(int64(p1[i]) - ((d + f) >> 1))
			c2[i] = int32(f - d)
		}
	case 6:
		for i := range n {
			d := int64(p0[i])
			e := int64(p1[i])
			f := int64(p2[i])
			bv := d - f
			tmp := f + (bv >> 1)
			cv := e - tmp
			c0[i] = int32(tmp + (cv >> 1))
			c1[i] = int32(bv)
			c2[i] = int32(cv)
		}
	}
	return c0, c1, c2
}

// selectBestRCT 通过采样评估全部42种可逆颜色变换的邻域梯度残差能量并选出最优RCT编号
// 入参: r 首个通道样本, g 第二通道样本, b 第三通道样本, w 通道宽度, h 通道高度
// 返回: int 最优RCT变换编号（0表示不应用RCT）
func selectBestRCT(r, g, b []int32, w, h int) int {
	stride := 1
	if w*h > 4096 {
		stride = max(1, int(math.Sqrt(float64(w*h)/4096.0)))
	}
	gw := (w + stride - 1) / stride
	gh := (h + stride - 1) / stride
	pairs := make([][6]int32, 0, gw*gh*2)
	for y := 0; y < h; y += stride {
		row := y * w
		for x := 0; x < w; x += stride {
			idx := row + x
			r0, g0, b0 := r[idx], g[idx], b[idx]
			if x > 0 {
				pairs = append(pairs, [6]int32{r0, g0, b0, r[idx-1], g[idx-1], b[idx-1]})
			}
			if y > 0 {
				pairs = append(pairs, [6]int32{r0, g0, b0, r[idx-w], g[idx-w], b[idx-w]})
			}
		}
	}
	bestType := 0
	bestCost := int64(math.MaxInt64)
	for perm := range 6 {
		i0 := perm % 3
		i1 := (perm + 1 + perm/3) % 3
		i2 := (perm + 2 - perm/3) % 3
		var sDD, sDE, sDF, sDED, sDFD, sDEAvg, s6 int64
		for i := range pairs {
			p := &pairs[i]
			d0, e0, f0 := int64(p[i0]), int64(p[i1]), int64(p[i2])
			d1, e1, f1 := int64(p[3+i0]), int64(p[3+i1]), int64(p[3+i2])
			sDD += abs64(d0 - d1)
			sDE += abs64(e0 - e1)
			sDF += abs64(f0 - f1)
			sDED += abs64((e0 - d0) - (e1 - d1))
			sDFD += abs64((f0 - d0) - (f1 - d1))
			sDEAvg += abs64((e0 - ((d0 + f0) >> 1)) - (e1 - ((d1 + f1) >> 1)))
			bv0 := d0 - f0
			t0 := f0 + (bv0 >> 1)
			c0 := e0 - t0
			a0 := t0 + (c0 >> 1)
			bv1 := d1 - f1
			t1 := f1 + (bv1 >> 1)
			c1 := e1 - t1
			a1 := t1 + (c1 >> 1)
			s6 += abs64(a0-a1) + abs64(bv0-bv1) + abs64(c0-c1)
		}
		costs := [7]int64{
			sDD + sDE + sDF,
			sDD + sDE + sDFD,
			sDD + sDED + sDF,
			sDD + sDED + sDFD,
			sDD + sDEAvg + sDF,
			sDD + sDEAvg + sDFD,
			s6,
		}
		base := perm * 7
		for typ := range 7 {
			if costs[typ] < bestCost {
				bestCost = costs[typ]
				bestType = base + typ
			}
		}
	}
	return bestType
}

// applyForwardRCT 在前三通道同尺寸同移位时选择并就地应用可逆颜色正变换
// 入参: mi 待变换的Modular图像, autoRCT 是否自动优选最优RCT编号
// 返回: modularTransform 应用的RCT变换描述, bool 是否实际执行了非恒等RCT变换
func applyForwardRCT(mi *modularImage, autoRCT bool) (modularTransform, bool) {
	if len(mi.channels) < 3 ||
		mi.channels[0].w != mi.channels[1].w || mi.channels[0].h != mi.channels[1].h ||
		mi.channels[0].w != mi.channels[2].w || mi.channels[0].h != mi.channels[2].h ||
		mi.channels[0].hshift != mi.channels[1].hshift || mi.channels[0].vshift != mi.channels[1].vshift ||
		mi.channels[0].hshift != mi.channels[2].hshift || mi.channels[0].vshift != mi.channels[2].vshift {
		return modularTransform{}, false
	}
	rctType := 6
	if autoRCT {
		rctType = selectBestRCT(mi.channels[0].data, mi.channels[1].data, mi.channels[2].data, mi.channels[0].w, mi.channels[0].h)
	}
	if rctType == 0 {
		return modularTransform{}, false
	}
	c0, c1, c2 := forwardRCT(mi.channels[0].data, mi.channels[1].data, mi.channels[2].data, rctType)
	mi.channels[0].data = c0
	mi.channels[1].data = c1
	mi.channels[2].data = c2
	return modularTransform{id: modTransformRCT, beginC: 0, rctType: rctType}, true
}

// horizFSqueeze 使用SIMD与多核行分片对单通道执行水平方向Squeeze正向小波分解
// 入参: in 输入Modular通道
// 返回: modularChannel 水平低频均值通道, modularChannel 水平高频残差通道
func horizFSqueeze(in modularChannel) (modularChannel, modularChannel) {
	w, h := in.w, in.h
	w1 := (w + 1) / 2
	w2 := w / 2
	out1 := make([]int32, w1*h)
	out2 := make([]int32, w2*h)
	if w > 0 && h > 0 {
		if w2 == 0 {
			for y := range h {
				out1[y] = in.data[y*w]
			}
		} else {
			innerEnd := min(w2, w1-1)
			innerN := innerEnd - 1
			parallelRows(w, h, func(y0, y1 int) {
				for y := y0; y < y1; y++ {
					src := in.data[y*w : (y+1)*w]
					r1 := out1[y*w1 : (y+1)*w1]
					r2 := out2[y*w2 : (y+1)*w2]
					avgArgs := horizFSqueezeAvgRowArgs{src: &src[0], r1: &r1[0], w2: int64(w2)}
					horizFSqueezeAvgRowSIMD(&avgArgs)
					if w1 > w2 {
						r1[w2] = src[2*w2]
					}
					first0 := int64(src[0])
					second0 := int64(src[1])
					avg0 := int64(r1[0])
					nextAvg0 := avg0
					if w1 > 1 {
						nextAvg0 = int64(r1[1])
					}
					r2[0] = int32((first0 - second0) - squeezeTendency(avg0, avg0, nextAvg0))
					if innerN > 0 {
						resArgs := horizFSqueezeResRowArgs{src: &src[2], r1: &r1[1], r2: &r2[1], n: int64(innerN)}
						horizFSqueezeResRowSIMD(&resArgs)
					}
					if w2 > 1 && innerEnd < w2 {
						lx := w2 - 1
						firstL := int64(src[2*lx])
						secondL := int64(src[2*lx+1])
						avgL := int64(r1[lx])
						leftL := int64(src[2*lx-1])
						r2[lx] = int32((firstL - secondL) - squeezeTendency(leftL, avgL, avgL))
					}
				}
			})
		}
	}
	hs := in.hshift
	if hs >= 0 {
		hs++
	}
	return modularChannel{w: w1, h: h, hshift: hs, vshift: in.vshift, quantStep: in.quantStep, data: out1},
		modularChannel{w: w2, h: h, hshift: hs, vshift: in.vshift, quantStep: in.quantStep, data: out2}
}

// vertFSqueeze 使用SIMD与单趟行带流水线多核对单通道执行垂直方向Squeeze正向小波分解
// 入参: in 输入Modular通道
// 返回: modularChannel 垂直低频均值通道, modularChannel 垂直高频残差通道
func vertFSqueeze(in modularChannel) (modularChannel, modularChannel) {
	w, h := in.w, in.h
	h1 := (h + 1) / 2
	h2 := h / 2
	out1 := make([]int32, w*h1)
	out2 := make([]int32, w*h2)
	if w > 0 && h > 0 {
		if h1 > h2 {
			copy(out1[h2*w:(h2+1)*w], in.data[(2*h2)*w:(2*h2+1)*w])
		}
		if h2 > 0 {
			wn := int64(w)
			parallelRows(w, h2, func(y0, y1 int) {
				if y0 >= y1 {
					return
				}
				a0 := vertFSqueezeAvgRowArgs{
					s0: &in.data[(2*y0)*w],
					s1: &in.data[(2*y0+1)*w],
					r1: &out1[y0*w],
					n:  wn,
				}
				vertFSqueezeAvgRowSIMD(&a0)
				for y := y0; y < y1-1; y++ {
					ny := y + 1
					an := vertFSqueezeAvgRowArgs{
						s0: &in.data[(2*ny)*w],
						s1: &in.data[(2*ny+1)*w],
						r1: &out1[ny*w],
						n:  wn,
					}
					vertFSqueezeAvgRowSIMD(&an)
					topPtr := &out1[y*w]
					if y > 0 {
						topPtr = &in.data[(2*y-1)*w]
					}
					ra := vertFSqueezeResRowArgs{
						s0:     &in.data[(2*y)*w],
						s1:     &in.data[(2*y+1)*w],
						r1:     &out1[y*w],
						r1Next: &out1[ny*w],
						top:    topPtr,
						r2:     &out2[y*w],
						n:      wn,
					}
					vertFSqueezeResRowSIMD(&ra)
				}
				last := y1 - 1
				var r1NextPtr *int32
				if y1 < h2 {
					seamRow := make([]int32, w)
					sa := vertFSqueezeAvgRowArgs{
						s0: &in.data[(2*y1)*w],
						s1: &in.data[(2*y1+1)*w],
						r1: &seamRow[0],
						n:  wn,
					}
					vertFSqueezeAvgRowSIMD(&sa)
					r1NextPtr = &seamRow[0]
				} else if h1 > h2 {
					r1NextPtr = &out1[h2*w]
				} else {
					r1NextPtr = &out1[last*w]
				}
				topPtr := &out1[last*w]
				if last > 0 {
					topPtr = &in.data[(2*last-1)*w]
				}
				rl := vertFSqueezeResRowArgs{
					s0:     &in.data[(2*last)*w],
					s1:     &in.data[(2*last+1)*w],
					r1:     &out1[last*w],
					r1Next: r1NextPtr,
					top:    topPtr,
					r2:     &out2[last*w],
					n:      wn,
				}
				vertFSqueezeResRowSIMD(&rl)
			})
		}
	}
	vs := in.vshift
	if vs >= 0 {
		vs++
	}
	return modularChannel{w: w, h: h1, hshift: in.hshift, vshift: vs, quantStep: in.quantStep, data: out1},
		modularChannel{w: w, h: h2, hshift: in.hshift, vshift: vs, quantStep: in.quantStep, data: out2}
}

// applyForwardDefaultSqueeze 按默认Squeeze参数序列对Modular图像执行正向多级小波分解，并在单像素宽或高图像上裁剪空残差步骤以返回显式参数
// 入参: mi 待就地分解的Modular图像
// 返回: []squeezeParam 需显式写入的Squeeze参数列表（nil表示使用默认Squeeze）
func applyForwardDefaultSqueeze(mi *modularImage) []squeezeParam {
	sp := defaultSqueezeParams(mi)
	canExplicit := len(sp) > 0 && len(sp) <= 296
	if canExplicit {
		for _, p := range sp {
			if p.numC > 19 {
				canExplicit = false
				break
			}
		}
	}
	var applied []squeezeParam
	filtered := false
	for _, p := range sp {
		if canExplicit && p.beginC < len(mi.channels) {
			noOp := true
			for c := p.beginC; c < p.beginC+p.numC && c < len(mi.channels); c++ {
				if (p.horizontal && mi.channels[c].w > 1) || (!p.horizontal && mi.channels[c].h > 1) {
					noOp = false
					break
				}
			}
			if noOp {
				filtered = true
				continue
			}
		}
		begin := p.beginC
		end := begin + p.numC - 1
		r := len(mi.channels)
		if p.inPlace {
			r = end + 1
		}
		res := make([]modularChannel, p.numC)
		for c := begin; c <= end; c++ {
			if p.horizontal {
				mi.channels[c], res[c-begin] = horizFSqueeze(mi.channels[c])
			} else {
				mi.channels[c], res[c-begin] = vertFSqueeze(mi.channels[c])
			}
		}
		next := make([]modularChannel, 0, len(mi.channels)+len(res))
		next = append(next, mi.channels[:r]...)
		next = append(next, res...)
		next = append(next, mi.channels[r:]...)
		mi.channels = next
		applied = append(applied, p)
	}
	if filtered && len(applied) > 0 {
		return applied
	}
	return nil
}

// applySqueezeBandQuant 对有损Squeeze分解后的低频根通道与多级高频残差通道赋予频段加权量化步长
// 入参: mi 已完成Squeeze分解的Modular图像, rootCount Squeeze分解前的原始非元通道数
func applySqueezeBandQuant(mi *modularImage, rootCount int) {
	meta := mi.nbMetaChannels
	for i := meta; i < len(mi.channels); i++ {
		ch := &mi.channels[i]
		if ch.quantStep <= 1 {
			continue
		}
		base := ch.quantStep
		if i < meta+rootCount {
			ch.quantStep = 1
			continue
		}
		lvl := ch.hshift + ch.vshift
		switch {
		case lvl <= 2:
			ch.quantStep = base
		case lvl <= 4:
			ch.quantStep = max(int32(1), (base*3+2)/4)
		case lvl <= 6:
			ch.quantStep = max(int32(1), (base+1)/2)
		default:
			ch.quantStep = max(int32(1), (base+2)/4)
		}
	}
}

// tryForwardPalette 尝试将同尺寸多通道图像压缩为调色板元通道与索引通道
// 入参: channels 待尝试编码的通道列表, maxColors 允许的最大调色板颜色数
// 返回: modularChannel 调色板元通道, modularChannel 像素索引通道, modularTransform 调色板变换描述, bool 是否成功应用调色板变换
func tryForwardPalette(channels []modularChannel, maxColors int) (modularChannel, modularChannel, modularTransform, bool) {
	numC := len(channels)
	if numC == 0 || numC > 4 {
		return modularChannel{}, modularChannel{}, modularTransform{}, false
	}
	w, h := channels[0].w, channels[0].h
	if w*h < 16 {
		return modularChannel{}, modularChannel{}, modularTransform{}, false
	}
	for c := 1; c < numC; c++ {
		if channels[c].w != w || channels[c].h != h || channels[c].hshift != channels[0].hshift || channels[c].vshift != channels[0].vshift {
			return modularChannel{}, modularChannel{}, modularTransform{}, false
		}
	}
	type palKey [4]int32
	colorMap := make(map[palKey]int32, min(maxColors, 256))
	colors := make([]palKey, 0, min(maxColors, 256))
	n := w * h
	idxData := make([]int32, n)
	for i := range n {
		var key palKey
		for c := range numC {
			key[c] = channels[c].data[i]
		}
		idx, ok := colorMap[key]
		if !ok {
			if len(colors) >= maxColors {
				return modularChannel{}, modularChannel{}, modularTransform{}, false
			}
			idx = int32(len(colors))
			colorMap[key] = idx
			colors = append(colors, key)
		}
		idxData[i] = idx
	}
	nbCol := len(colors)
	if nbCol == 0 || nbCol*2 > n {
		return modularChannel{}, modularChannel{}, modularTransform{}, false
	}
	order := make([]int, nbCol)
	for i := range nbCol {
		order[i] = i
	}
	sort.Slice(order, func(i, j int) bool {
		a, b := colors[order[i]], colors[order[j]]
		switch numC {
		case 1:
			return a[0] < b[0]
		case 2:
			if a[1] != b[1] {
				return a[1] < b[1]
			}
			return a[0] < b[0]
		case 4:
			if a[3] != b[3] {
				return a[3] < b[3]
			}
			la := 2*int64(a[0]) + 5*int64(a[1]) + int64(a[2])
			lb := 2*int64(b[0]) + 5*int64(b[1]) + int64(b[2])
			if la != lb {
				return la < lb
			}
		default:
			la := 2*int64(a[0]) + 5*int64(a[1]) + int64(a[2])
			lb := 2*int64(b[0]) + 5*int64(b[1]) + int64(b[2])
			if la != lb {
				return la < lb
			}
		}
		for c := range numC {
			if a[c] != b[c] {
				return a[c] < b[c]
			}
		}
		return false
	})
	oldToNew := make([]int32, nbCol)
	sortedColors := make([]palKey, nbCol)
	for newIdx, oldIdx := range order {
		oldToNew[oldIdx] = int32(newIdx)
		sortedColors[newIdx] = colors[oldIdx]
	}
	for i, oldIdx := range idxData {
		idxData[i] = oldToNew[oldIdx]
	}
	palData := make([]int32, nbCol*numC)
	for c := range numC {
		rowOff := c * nbCol
		for i := range nbCol {
			palData[rowOff+i] = sortedColors[i][c]
		}
	}
	palCh := modularChannel{w: nbCol, h: numC, hshift: -1, vshift: -1, data: palData}
	idxCh := modularChannel{w: w, h: h, hshift: channels[0].hshift, vshift: channels[0].vshift, data: idxData}
	tr := modularTransform{
		id:        modTransformPalette,
		beginC:    0,
		numC:      numC,
		nbColours: nbCol,
		nbDeltas:  0,
		dPred:     0,
	}
	return palCh, idxCh, tr, true
}

// tryForwardDeltaPalette 在精确颜色数超出调色板上限时尝试以高频绝对色与Gradient预测增量色联合编码无损DeltaPalette
// 入参: channels 待尝试编码的通道列表, maxColors 允许的绝对色与增量色总条目上限
// 返回: modularChannel 调色板元通道, modularChannel 像素索引通道, modularTransform 调色板变换描述, bool 是否成功应用增量调色板
func tryForwardDeltaPalette(channels []modularChannel, maxColors int) (modularChannel, modularChannel, modularTransform, bool) {
	numC := len(channels)
	if (numC != 3 && numC != 4) || maxColors < 32 {
		return modularChannel{}, modularChannel{}, modularTransform{}, false
	}
	w, h := channels[0].w, channels[0].h
	n := w * h
	if n < 64 {
		return modularChannel{}, modularChannel{}, modularTransform{}, false
	}
	for c := 1; c < numC; c++ {
		if channels[c].w != w || channels[c].h != h || channels[c].hshift != channels[0].hshift || channels[c].vshift != channels[0].vshift {
			return modularChannel{}, modularChannel{}, modularTransform{}, false
		}
	}
	type palKey [4]int32
	counts := make(map[palKey]int, 512)
	for i := range n {
		var key palKey
		for c := range numC {
			key[c] = channels[c].data[i]
		}
		counts[key]++
		if len(counts) > maxColors*8 {
			return modularChannel{}, modularChannel{}, modularTransform{}, false
		}
	}
	type colorFreq struct {
		key  palKey
		freq int
	}
	allCols := make([]colorFreq, 0, len(counts))
	for k, f := range counts {
		allCols = append(allCols, colorFreq{key: k, freq: f})
	}
	sort.Slice(allCols, func(i, j int) bool {
		if allCols[i].freq != allCols[j].freq {
			return allCols[i].freq > allCols[j].freq
		}
		for c := range numC {
			if allCols[i].key[c] != allCols[j].key[c] {
				return allCols[i].key[c] < allCols[j].key[c]
			}
		}
		return false
	})
	nbCol := min(len(allCols), min(maxColors/2, 128))
	if nbCol == 0 {
		return modularChannel{}, modularChannel{}, modularTransform{}, false
	}
	absColors := make([]palKey, nbCol)
	for i := range nbCol {
		absColors[i] = allCols[i].key
	}
	sort.Slice(absColors, func(i, j int) bool {
		a, b := absColors[i], absColors[j]
		if numC == 4 && a[3] != b[3] {
			return a[3] < b[3]
		}
		la := 2*int64(a[0]) + 5*int64(a[1]) + int64(a[2])
		lb := 2*int64(b[0]) + 5*int64(b[1]) + int64(b[2])
		if la != lb {
			return la < lb
		}
		for c := range numC {
			if a[c] != b[c] {
				return a[c] < b[c]
			}
		}
		return false
	})
	absMap := make(map[palKey]int32, nbCol)
	for i, k := range absColors {
		absMap[k] = int32(i)
	}
	deltaMap := make(map[palKey]int32, min(maxColors, 256))
	deltas := make([]palKey, 0, min(maxColors, 256))
	rawIdx := make([]int32, n)
	isDeltaFlag := make([]bool, n)
	for y := range h {
		rowOff := y * w
		for x := range w {
			pos := rowOff + x
			var key palKey
			for c := range numC {
				key[c] = channels[c].data[pos]
			}
			if aIdx, ok := absMap[key]; ok {
				rawIdx[pos] = aIdx
				continue
			}
			var dk palKey
			for c := range numC {
				wv, nv, nwv, nev, nnv, neev, wwv := modNeighbors(channels[c].data, w, x, y)
				pred := modPredict(5, wv, nv, nwv, nev, nnv, neev, wwv, 0)
				diff := int64(key[c]) - pred
				if diff < math.MinInt32 || diff > math.MaxInt32 {
					return modularChannel{}, modularChannel{}, modularTransform{}, false
				}
				dk[c] = int32(diff)
			}
			dIdx, ok := deltaMap[dk]
			if !ok {
				if nbCol+len(deltas) >= maxColors {
					return modularChannel{}, modularChannel{}, modularTransform{}, false
				}
				dIdx = int32(len(deltas))
				deltaMap[dk] = dIdx
				deltas = append(deltas, dk)
			}
			rawIdx[pos] = dIdx
			isDeltaFlag[pos] = true
		}
	}
	nbDel := len(deltas)
	palSize := nbCol + nbDel
	if nbDel == 0 || palSize > maxColors || palSize*2 > n {
		return modularChannel{}, modularChannel{}, modularTransform{}, false
	}
	idxData := make([]int32, n)
	for i := range n {
		if isDeltaFlag[i] {
			idxData[i] = rawIdx[i]
		} else {
			idxData[i] = int32(nbDel) + rawIdx[i]
		}
	}
	palData := make([]int32, palSize*numC)
	for c := range numC {
		rowOff := c * palSize
		for i := range nbDel {
			palData[rowOff+i] = deltas[i][c]
		}
		for i := range nbCol {
			palData[rowOff+nbDel+i] = absColors[i][c]
		}
	}
	palCh := modularChannel{w: palSize, h: numC, hshift: -1, vshift: -1, data: palData}
	idxCh := modularChannel{w: w, h: h, hshift: channels[0].hshift, vshift: channels[0].vshift, data: idxData}
	tr := modularTransform{
		id:        modTransformPalette,
		beginC:    0,
		numC:      numC,
		nbColours: nbCol,
		nbDeltas:  nbDel,
		dPred:     5,
	}
	return palCh, idxCh, tr, true
}

// writeMATree 将元自适应决策树节点序列以6上下文前缀码熵流写入位写入器
// 入参: bw 目标位写入器, nodes 按层序排列的决策树节点切片
func writeMATree(bw *bitWriter, nodes []maNode) {
	tokens := make([]entropyToken, 0, len(nodes)*5)
	for _, nd := range nodes {
		if nd.property >= 0 {
			tokens = append(tokens,
				entropyToken{ctx: 1, val: uint32(nd.property + 1)},
				entropyToken{ctx: 0, val: packSigned(nd.value)},
			)
		} else {
			mul := nd.multiplier
			if mul < 1 {
				mul = 1
			}
			mulLog := uint32(bits.TrailingZeros32(uint32(mul)))
			if mulLog > 30 {
				mulLog = 30
			}
			mulBits := (uint32(mul) >> mulLog) - 1
			tokens = append(tokens,
				entropyToken{ctx: 1, val: 0},
				entropyToken{ctx: 2, val: uint32(nd.predictor)},
				entropyToken{ctx: 3, val: packSigned(nd.offset)},
				entropyToken{ctx: 4, val: mulLog},
				entropyToken{ctx: 5, val: mulBits},
			)
		}
	}
	encodeEntropyStreamPrefix(bw, 6, tokens, []uint8{0, 1, 2, 3, 4, 5}, nil)
}

// flattenMATreeBuildNode 将二叉树形式的决策树节点按层序扁平化为JXL位流所需的maNode数组
// 入参: root 决策树根节点
// 返回: []maNode 层序排列的maNode切片, int 叶节点上下文总数
func flattenMATreeBuildNode(root *maTreeBuildNode) ([]maNode, int) {
	queue := []*maTreeBuildNode{root}
	nodes := make([]maNode, 0, 16)
	leafCtx := uint32(0)
	for head := 0; head < len(queue); head++ {
		cur := queue[head]
		if cur.prop >= 0 {
			leftIdx := uint32(len(queue))
			queue = append(queue, cur.left, cur.right)
			nodes = append(nodes, maNode{
				property: cur.prop,
				value:    cur.val,
				left:     leftIdx,
				right:    leftIdx + 1,
			})
		} else {
			nodes = append(nodes, maNode{
				property:   -1,
				ctx:        leafCtx,
				predictor:  cur.pred,
				multiplier: cur.mul,
			})
			leafCtx++
		}
	}
	return nodes, int(leafCtx)
}

// initModNLog2NTab 懒初始化Modular决策树熵估计使用的n*log2(n)查表
func initModNLog2NTab() {
	modNLog2NOnce.Do(func() {
		for i := 1; i < len(modNLog2NTab); i++ {
			f := float64(i)
			modNLog2NTab[i] = f * math.Log2(f)
		}
	})
}

// modNLog2N 返回非负整数c对应的c*log2(c)精确值
// 入参: c 样本计数
// 返回: float64 对应的c*log2(c)值
func modNLog2N(c int) float64 {
	if c <= 0 {
		return 0
	}
	if c < len(modNLog2NTab) {
		return modNLog2NTab[c]
	}
	f := float64(c)
	return f * math.Log2(f)
}

// quickSelectInt32 使用三路分区就地选取切片按升序排列后的第k个元素
// 入参: a 待部分排序的int32切片, k 目标顺序统计量索引
// 返回: int32 第k小的元素值
func quickSelectInt32(a []int32, k int) int32 {
	lo, hi := 0, len(a)-1
	for lo < hi {
		mid := lo + (hi-lo)>>1
		if a[mid] < a[lo] {
			a[lo], a[mid] = a[mid], a[lo]
		}
		if a[hi] < a[lo] {
			a[lo], a[hi] = a[hi], a[lo]
		}
		if a[mid] < a[hi] {
			a[mid], a[hi] = a[hi], a[mid]
		}
		pivot := a[hi]
		lt, i, gt := lo, lo, hi
		for i <= gt {
			v := a[i]
			if v < pivot {
				a[lt], a[i] = v, a[lt]
				lt++
				i++
			} else if v > pivot {
				a[i], a[gt] = a[gt], v
				gt--
			} else {
				i++
			}
		}
		if k < lt {
			hi = lt - 1
		} else if k > gt {
			lo = gt + 1
		} else {
			return pivot
		}
	}
	return a[lo]
}

// evalModHistBits 由预测器比特长度直方图和额外尾数比特总和评估最优预测器与总比特代价
// 入参: n 样本总数, numPreds 候选预测器数量, candPreds 候选预测器编号列表, hist 各预测器比特长度直方图, extra 各预测器额外尾数比特和, maxBit 最大有效比特桶索引
// 返回: uint8 最优预测器编号, float64 估计总比特数
func evalModHistBits(n, numPreds int, candPreds []uint8, hist *[5][33]int, extra *[5]int, maxBit int) (uint8, float64) {
	bestPred := candPreds[0]
	bestBits := math.MaxFloat64
	nLogN := modNLog2N(n)
	for pi := range numPreds {
		ent := nLogN
		h := &hist[pi]
		for b := 0; b <= maxBit; b++ {
			if c := h[b]; c > 0 {
				ent -= modNLog2N(c)
			}
		}
		tot := ent + float64(extra[pi])
		if tot < bestBits {
			bestBits = tot
			bestPred = candPreds[pi]
		}
	}
	return bestPred, bestBits
}

// buildChannelDataDrivenSubtree 基于单通道局部采样统计通过33桶熵增益贪心构建通道级决策子树，支持配置最大深度、分裂增益与跨通道参考属性
// 入参: ch 待建模通道, prevCh 可选前一参考同尺寸通道（非nil且mul==1时评估Property16/18跨通道属性）, defaultPred 默认预测器编号, mul 通道量化步长, allowWP 是否允许评估加权预测器, wp 加权预测器参数, maxDepth 最大分裂深度, minGain 最小分裂熵增益阈值
// 返回: *maTreeBuildNode 该通道的最优决策子树根节点
func buildChannelDataDrivenSubtree(ch, prevCh *modularChannel, defaultPred uint8, mul int32, allowWP bool, wp wpParams, maxDepth int, minGain float64) *maTreeBuildNode {
	if ch.w <= 0 || ch.h <= 0 || ch.w*ch.h < 128 {
		return &maTreeBuildNode{prop: -1, pred: defaultPred, mul: mul}
	}
	initModNLog2NTab()
	if maxDepth <= 0 {
		maxDepth = 3
	}
	if minGain <= 0 {
		minGain = 180.0
	}
	var candPreds []uint8
	if defaultPred == 0 {
		candPreds = []uint8{0}
	} else if allowWP {
		candPreds = []uint8{1, 2, 5, 6, 13}
	} else {
		candPreds = []uint8{1, 2, 5, 13}
	}
	numPreds := len(candPreds)
	candProps := make([]int32, 0, 8)
	candProps = append(candProps, 4, 5, 10, 11, 12)
	if allowWP && defaultPred != 0 {
		candProps = append(candProps, 15)
	}
	usePrev := prevCh != nil && mul <= 1 && prevCh.w == ch.w && prevCh.h == ch.h && prevCh.hshift == ch.hshift && prevCh.vshift == ch.vshift && len(prevCh.data) >= ch.w*ch.h
	if usePrev {
		candProps = append(candProps, 16, 18)
	}
	numProps := len(candProps)
	w, h := ch.w, ch.h
	subW, subH := min(w, 256), min(h, 256)
	ox := (w - subW) / 2
	oy := (h - subH) / 2
	step := 1
	if subW*subH > 8192 {
		step = 2
	}
	estCap := ((subW + step - 1) / step) * ((subH + step - 1) / step)
	var work *modTreeWork
	if wObj, ok := modTreeWorkPool.Get().(*modTreeWork); ok {
		work = wObj
	} else {
		work = &modTreeWork{}
	}
	defer func() {
		if cap(work.valsBuf) <= 32768 {
			modTreeWorkPool.Put(work)
		}
	}()
	if cap(work.valsBuf) < estCap {
		for i := range 8 {
			work.props[i] = make([]int32, estCap)
		}
		for i := range 5 {
			work.bits[i] = make([]uint8, estCap)
		}
		work.valsBuf = make([]int32, estCap)
		work.scratchI32 = make([]int32, estCap)
		work.scratchU8 = make([]uint8, estCap)
	} else {
		for i := range numProps {
			work.props[i] = work.props[i][:estCap]
		}
		for i := range numPreds {
			work.bits[i] = work.bits[i][:estCap]
		}
		work.valsBuf = work.valsBuf[:estCap]
		work.scratchI32 = work.scratchI32[:estCap]
		work.scratchU8 = work.scratchU8[:estCap]
	}
	var wst *wpState
	if allowWP && defaultPred != 0 {
		wst = getWPState(wp, subW)
		defer putWPState(wst)
	}
	var subData []int32
	if ox == 0 && oy == 0 && subW == w && subH == h {
		subData = ch.data[:w*h]
	} else {
		subBuf := getModInt32Buf(subW * subH)
		defer putModInt32Buf(subBuf)
		subData = subBuf.data
		for y := range subH {
			copy(subData[y*subW:(y+1)*subW], ch.data[(oy+y)*w+ox:(oy+y)*w+ox+subW])
		}
	}
	var prevSub []int32
	if usePrev {
		if ox == 0 && oy == 0 && subW == w && subH == h {
			prevSub = prevCh.data[:w*h]
		} else {
			prevBuf := getModInt32Buf(subW * subH)
			defer putModInt32Buf(prevBuf)
			prevSub = prevBuf.data
			for y := range subH {
				copy(prevSub[y*subW:(y+1)*subW], prevCh.data[(oy+y)*w+ox:(oy+y)*w+ox+subW])
			}
		}
	}
	mul64 := int64(mul)
	maxBit := 0
	nSamples := 0
	p0, p1, p2, p3, p4 := work.props[0], work.props[1], work.props[2], work.props[3], work.props[4]
	collectAt := func(x, y, rowOff int, wv, nv, nwv, nev, nnv, neev, wwv, wpPred int64, maxErr int32) {
		idx := nSamples
		nSamples++
		p0[idx] = absInt32Safe(nv)
		p1[idx] = absInt32Safe(wv)
		p2[idx] = int32(wv - nwv)
		p3[idx] = int32(nwv - nv)
		p4[idx] = int32(nv - nev)
		nextP := 5
		if wst != nil {
			work.props[nextP][idx] = maxErr
			nextP++
		}
		if usePrev {
			rC := int64(prevSub[rowOff+x])
			var rW, rN, rNW int64
			if x > 0 {
				rW = int64(prevSub[rowOff+x-1])
			}
			if y > 0 {
				rN = int64(prevSub[(y-1)*subW+x])
			} else {
				rN = rW
			}
			if x > 0 && y > 0 {
				rNW = int64(prevSub[(y-1)*subW+x-1])
			} else {
				rNW = rW
			}
			rG := clamp64(rW+rN-rNW, min(rW, rN), max(rW, rN))
			work.props[nextP][idx] = absInt32Safe(rC)
			work.props[nextP+1][idx] = absInt32Safe(rC - rG)
		}
		curVal := int64(subData[rowOff+x])
		for pi, pr := range candPreds {
			predVal := modPredict(pr, wv, nv, nwv, nev, nnv, neev, wwv, wpPred)
			rawDiff := curVal - predVal
			var qDiff int64
			if mul64 <= 1 {
				qDiff = rawDiff
			} else if rawDiff >= 0 {
				qDiff = (rawDiff + mul64/2) / mul64
			} else {
				qDiff = -((-rawDiff + mul64/2) / mul64)
			}
			u := packSigned(int32(clamp64(qDiff, math.MinInt32, math.MaxInt32)))
			bl := bits.Len32(u)
			if bl > maxBit {
				maxBit = bl
			}
			work.bits[pi][idx] = uint8(bl)
		}
	}
	if wst != nil {
		for y := range subH {
			if y > 0 {
				wst.nextRow()
			}
			rowOff := y * subW
			yTake := (y % step) == 0
			for x := range subW {
				wv, nv, nwv, nev, nnv, neev, wwv := modNeighbors(subData, subW, x, y)
				wpPred, maxErr := wst.predict(x, y, wv, nv, nwv, nev, nnv)
				wst.update(x, int64(subData[rowOff+x]))
				if !yTake || (x%step) != 0 {
					continue
				}
				collectAt(x, y, rowOff, wv, nv, nwv, nev, nnv, neev, wwv, wpPred, maxErr)
			}
		}
	} else {
		for y := 0; y < subH; y += step {
			rowOff := y * subW
			for x := 0; x < subW; x += step {
				wv, nv, nwv, nev, nnv, neev, wwv := modNeighbors(subData, subW, x, y)
				collectAt(x, y, rowOff, wv, nv, nwv, nev, nnv, neev, wwv, 0, 0)
			}
		}
	}
	if nSamples < 128 {
		return &maTreeBuildNode{prop: -1, pred: defaultPred, mul: mul}
	}
	scaleRatio := float64(w*h) / float64(nSamples)
	valsBuf := work.valsBuf
	scratchI32 := work.scratchI32
	scratchU8 := work.scratchU8
	var splitRec func(lo, hi, depth int, mins, maxs [8]int32) *maTreeBuildNode
	splitRec = func(lo, hi, depth int, mins, maxs [8]int32) *maTreeBuildNode {
		n := hi - lo
		var parentHist [5][33]int
		var parentExtra [5]int
		for pi := range numPreds {
			ph := &parentHist[pi]
			for _, b := range work.bits[pi][lo:hi] {
				ph[b]++
			}
			ex := 0
			for b := 2; b <= maxBit; b++ {
				ex += (b - 1) * ph[b]
			}
			parentExtra[pi] = ex
		}
		bestPred, baseBits := evalModHistBits(n, numPreds, candPreds, &parentHist, &parentExtra, maxBit)
		if depth >= maxDepth || n < 128 {
			return &maTreeBuildNode{prop: -1, pred: bestPred, mul: mul}
		}
		bestPropIdx := -1
		bestThresh := int32(0)
		bestGain := 0.0
		vals := valsBuf[:n]
		m := n / 2
		q1 := n / 4
		q3 := (n * 3) / 4
		var bSlices [5][]uint8
		for pi := range numPreds {
			bSlices[pi] = work.bits[pi][lo:hi]
		}
		for pIdx := range numProps {
			ps := work.props[pIdx][lo:hi]
			copy(vals, ps)
			t1 := quickSelectInt32(vals, m)
			t0 := quickSelectInt32(vals[:m], q1)
			t2 := quickSelectInt32(vals[m+1:], q3-m-1)
			threshs := [3]int32{t0, t1, t2}
			anyValid := false
			for ti, th := range threshs {
				if (ti == 0 || th != threshs[ti-1]) && th >= mins[pIdx] && th < maxs[pIdx] {
					anyValid = true
					break
				}
			}
			if !anyValid {
				continue
			}
			var segCnt [3]int
			var segHist [3][5][33]int
			if numPreds == 5 {
				b0, b1, b2, b3, b4 := bSlices[0], bSlices[1], bSlices[2], bSlices[3], bSlices[4]
				for i, v := range ps {
					if v <= t0 {
						continue
					}
					var seg int
					if v <= t1 {
						seg = 0
					} else if v <= t2 {
						seg = 1
					} else {
						seg = 2
					}
					segCnt[seg]++
					sh := &segHist[seg]
					sh[0][b0[i]]++
					sh[1][b1[i]]++
					sh[2][b2[i]]++
					sh[3][b3[i]]++
					sh[4][b4[i]]++
				}
			} else if numPreds == 4 {
				b0, b1, b2, b3 := bSlices[0], bSlices[1], bSlices[2], bSlices[3]
				for i, v := range ps {
					if v <= t0 {
						continue
					}
					var seg int
					if v <= t1 {
						seg = 0
					} else if v <= t2 {
						seg = 1
					} else {
						seg = 2
					}
					segCnt[seg]++
					sh := &segHist[seg]
					sh[0][b0[i]]++
					sh[1][b1[i]]++
					sh[2][b2[i]]++
					sh[3][b3[i]]++
				}
			} else {
				for i, v := range ps {
					if v <= t0 {
						continue
					}
					var seg int
					if v <= t1 {
						seg = 0
					} else if v <= t2 {
						seg = 1
					} else {
						seg = 2
					}
					segCnt[seg]++
					sh := &segHist[seg]
					for pi := range numPreds {
						sh[pi][bSlices[pi][i]]++
					}
				}
			}
			var segExtra [3][5]int
			for seg := range 3 {
				if segCnt[seg] == 0 {
					continue
				}
				sh := &segHist[seg]
				se := &segExtra[seg]
				for pi := range numPreds {
					ex := 0
					for b := 2; b <= maxBit; b++ {
						ex += (b - 1) * sh[pi][b]
					}
					se[pi] = ex
				}
			}
			var lHist, rHist [5][33]int
			var lExtra, rExtra [5]int
			lCnt := segCnt[0] + segCnt[1] + segCnt[2]
			for pi := range numPreds {
				lExtra[pi] = segExtra[0][pi] + segExtra[1][pi] + segExtra[2][pi]
				for b := 0; b <= maxBit; b++ {
					lHist[pi][b] = segHist[0][pi][b] + segHist[1][pi][b] + segHist[2][pi][b]
				}
			}
			for ti, th := range threshs {
				if ti > 0 {
					sIdx := ti - 1
					if sc := segCnt[sIdx]; sc > 0 {
						lCnt -= sc
						for pi := range numPreds {
							lExtra[pi] -= segExtra[sIdx][pi]
							for b := 0; b <= maxBit; b++ {
								lHist[pi][b] -= segHist[sIdx][pi][b]
							}
						}
					}
				}
				if ti > 0 && th == threshs[ti-1] {
					continue
				}
				if th < mins[pIdx] || th >= maxs[pIdx] {
					continue
				}
				rCnt := n - lCnt
				if lCnt < 64 || rCnt < 64 {
					continue
				}
				for pi := range numPreds {
					rExtra[pi] = parentExtra[pi] - lExtra[pi]
					for b := 0; b <= maxBit; b++ {
						rHist[pi][b] = parentHist[pi][b] - lHist[pi][b]
					}
				}
				_, lBits := evalModHistBits(lCnt, numPreds, candPreds, &lHist, &lExtra, maxBit)
				_, rBits := evalModHistBits(rCnt, numPreds, candPreds, &rHist, &rExtra, maxBit)
				gain := (baseBits - (lBits + rBits)) * scaleRatio
				if gain > bestGain {
					bestGain = gain
					bestPropIdx = pIdx
					bestThresh = th
				}
			}
		}
		if bestPropIdx < 0 || bestGain < minGain {
			return &maTreeBuildNode{prop: -1, pred: bestPred, mul: mul}
		}
		bp := work.props[bestPropIdx][lo:hi]
		sc32 := scratchI32[:n]
		sc8 := scratchU8[:n]
		var lPos int
		for pIdx := range numProps {
			if pIdx == bestPropIdx {
				continue
			}
			src := work.props[pIdx][lo:hi]
			lp, rp := 0, n
			for i, v := range bp {
				if v > bestThresh {
					sc32[lp] = src[i]
					lp++
				} else {
					rp--
					sc32[rp] = src[i]
				}
			}
			copy(src, sc32)
		}
		for pi := range numPreds {
			src := work.bits[pi][lo:hi]
			lp, rp := 0, n
			for i, v := range bp {
				if v > bestThresh {
					sc8[lp] = src[i]
					lp++
				} else {
					rp--
					sc8[rp] = src[i]
				}
			}
			copy(src, sc8)
		}
		lp, rp := 0, n
		for _, v := range bp {
			if v > bestThresh {
				sc32[lp] = v
				lp++
			} else {
				rp--
				sc32[rp] = v
			}
		}
		copy(bp, sc32)
		lPos = lp
		lMins, rMaxs := mins, maxs
		lMins[bestPropIdx] = bestThresh + 1
		rMaxs[bestPropIdx] = bestThresh
		return &maTreeBuildNode{
			prop:  candProps[bestPropIdx],
			val:   bestThresh,
			left:  splitRec(lo, lo+lPos, depth+1, lMins, maxs),
			right: splitRec(lo+lPos, hi, depth+1, mins, rMaxs),
		}
	}
	var initMins, initMaxs [8]int32
	for i := range 8 {
		initMins[i] = math.MinInt32
		initMaxs[i] = math.MaxInt32
	}
	return splitRec(0, nSamples, 0, initMins, initMaxs)
}

// buildChannelSubtreeMerged 按通道索引并发构建多个Modular通道的数据驱动子树并归并为单棵确定性二叉树
// 入参: mi Modular图像, numCh 参与建模的通道数量, predictors 各通道默认预测器列表, quantSteps 各通道量化步长列表, allowWP 是否允许使用加权预测器, dataDriven 是否启用数据驱动统计分裂, cfg 可选深度增益与跨通道配置
// 返回: *maTreeBuildNode 归并后的二叉树根节点
func buildChannelSubtreeMerged(mi *modularImage, numCh int, predictors []uint8, quantSteps []int32, allowWP, dataDriven bool, cfg modularEncodeConfig) *maTreeBuildNode {
	chanParam := func(c int) (uint8, int32) {
		if c < mi.nbMetaChannels {
			return 1, 1
		}
		return predictors[c], max(int32(1), quantSteps[c])
	}
	if !dataDriven {
		p0, q0 := chanParam(0)
		same := true
		for c := 1; c < numCh; c++ {
			pc, qc := chanParam(c)
			if pc != p0 || qc != q0 {
				same = false
				break
			}
		}
		if same {
			return &maTreeBuildNode{prop: -1, pred: p0, mul: q0}
		}
	}
	subtrees := make([]*maTreeBuildNode, numCh)
	buildOne := func(c int) {
		pr, qs := chanParam(c)
		if dataDriven && c >= mi.nbMetaChannels {
			var prevCh *modularChannel
			if cfg.useCrossChannel && qs <= 1 {
				ch := &mi.channels[c]
				for j := c - 1; j >= mi.nbMetaChannels; j-- {
					pj := &mi.channels[j]
					if pj.w == ch.w && pj.h == ch.h && pj.hshift == ch.hshift && pj.vshift == ch.vshift && len(pj.data) >= ch.w*ch.h {
						prevCh = pj
						break
					}
				}
			}
			subtrees[c] = buildChannelDataDrivenSubtree(&mi.channels[c], prevCh, pr, qs, allowWP, mi.wp, cfg.maMaxDepth, cfg.maSplitGain)
			return
		}
		subtrees[c] = &maTreeBuildNode{prop: -1, pred: pr, mul: qs}
	}
	nw := normalizeWorkers(cfg.workers)
	if dataDriven && numCh-mi.nbMetaChannels > 1 && nw > 1 {
		var parCh []int
		for c := range numCh {
			if c >= mi.nbMetaChannels && mi.channels[c].w*mi.channels[c].h >= 128 {
				parCh = append(parCh, c)
			} else {
				buildOne(c)
			}
		}
		if len(parCh) <= 1 {
			for _, c := range parCh {
				buildOne(c)
			}
		} else {
			lim := min(nw, len(parCh))
			var next atomic.Int64
			var wg sync.WaitGroup
			wg.Add(lim - 1)
			for range lim - 1 {
				go func() {
					for {
						i := int(next.Add(1) - 1)
						if i >= len(parCh) {
							break
						}
						buildOne(parCh[i])
					}
					wg.Done()
				}()
			}
			for {
				i := int(next.Add(1) - 1)
				if i >= len(parCh) {
					break
				}
				buildOne(parCh[i])
			}
			wg.Wait()
		}
	} else {
		for c := range numCh {
			buildOne(c)
		}
	}
	var mergeCh func(lo, hi int) *maTreeBuildNode
	mergeCh = func(lo, hi int) *maTreeBuildNode {
		if lo == hi {
			return subtrees[lo]
		}
		mid := (lo + hi) / 2
		return &maTreeBuildNode{
			prop:  0,
			val:   int32(mid),
			left:  mergeCh(mid+1, hi),
			right: mergeCh(lo, mid),
		}
	}
	return mergeCh(0, numCh-1)
}

// getModTokenBuf 从分桶对象池获取长度恰好为n的Modular熵令牌切片缓冲
// 入参: n 所需令牌数量
// 返回: *modTokenBuf 长度为n的令牌切片缓冲指针
func getModTokenBuf(n int) *modTokenBuf {
	bucket, allocCap := ansEncPoolBucket(n)
	if bucket >= 0 {
		for bIdx := bucket; bIdx <= min(bucket+1, ansEncPoolBuckets-1); bIdx++ {
			if b, ok := modTokenPools[bIdx].Get().(*modTokenBuf); ok && cap(b.data) >= n {
				b.data = b.data[:n]
				return b
			}
		}
	}
	return &modTokenBuf{data: make([]entropyToken, n, allocCap)}
}

// putModTokenBuf 将未超上限的Modular熵令牌切片缓冲归还对应分桶对象池
// 入参: b 待归还的令牌切片缓冲指针
func putModTokenBuf(b *modTokenBuf) {
	if b == nil {
		return
	}
	c := cap(b.data)
	if c < 1<<ansEncPoolMinBits || c > ansBitChunkMaxCap {
		return
	}
	bucket := bits.Len(uint(c)) - 1 - ansEncPoolMinBits
	if bucket >= 0 && bucket < ansEncPoolBuckets {
		b.data = b.data[:0]
		modTokenPools[bucket].Put(b)
	}
}

// collectModularChannelTokens 对单个Modular通道静态裁剪MA子树并执行预测量化，将令牌写入目标切片
// 入参: mi Modular图像, chIdx 通道索引, streamIdx 当前子流索引, nodes 层序MA树节点, allLossless 整棵树是否纯无损, keepRec 是否保留当前通道重构平面供后续通道引用, recChans 前序通道重构平面表, dst 预分配的当前通道目标令牌切片
// 返回: []int32 有损且需被后续跨通道引用的重构平面（否则返回nil）
func collectModularChannelTokens(mi *modularImage, chIdx, streamIdx int, nodes []maNode, allLossless, keepRec bool, recChans [][]int32, dst []entropyToken) []int32 {
	ch := &mi.channels[chIdx]
	w, h := ch.w, ch.h
	localNodes, usesWP, needPrevSub, _, propMask, predMask := filterMATree(nodes, int32(chIdx), int32(streamIdx))
	if len(localNodes) == 0 {
		return nil
	}
	var prevRefs []int
	if needPrevSub {
		minRef := mi.nbMetaChannels
		if chIdx < mi.nbMetaChannels {
			minRef = 0
		}
		for j := chIdx - 1; j >= minRef; j-- {
			pj := &mi.channels[j]
			if len(recChans[j]) >= w*h && pj.w == w && pj.h == h && pj.hshift == ch.hshift && pj.vshift == ch.vshift {
				prevRefs = append(prevRefs, j)
			}
		}
	}
	var wst *wpState
	if usesWP {
		wst = getWPState(mi.wp, w)
		defer putWPState(wst)
	}
	src := ch.data
	var rec []int32
	if allLossless {
		rec = src
	} else if keepRec {
		rec = make([]int32, w*h)
	} else {
		recBuf := getModInt32Buf(w * h)
		defer putModInt32Buf(recBuf)
		rec = recBuf.data
	}
	if localNodes[0].property < 0 {
		ln := &localNodes[0]
		pred := ln.predictor
		off := int64(ln.offset)
		mul := int64(ln.multiplier)
		lCtx := uint16(ln.ctx)
		if allLossless && !usesWP && off == 0 {
			switch pred {
			case 0:
				for i := range w * h {
					dst[i] = entropyToken{ctx: lCtx, val: packSigned(src[i])}
				}
				if keepRec {
					return rec
				}
				return nil
			case 1:
				for y := range h {
					rowOff := y * w
					var wv int64
					if y > 0 {
						wv = int64(src[rowOff-w])
					}
					dst[rowOff] = entropyToken{ctx: lCtx, val: packSigned(int32(int64(src[rowOff]) - wv))}
					for x := 1; x < w; x++ {
						dst[rowOff+x] = entropyToken{ctx: lCtx, val: packSigned(int32(int64(src[rowOff+x]) - int64(src[rowOff+x-1])))}
					}
				}
				if keepRec {
					return rec
				}
				return nil
			case 2:
				dst[0] = entropyToken{ctx: lCtx, val: packSigned(src[0])}
				for x := 1; x < w; x++ {
					dst[x] = entropyToken{ctx: lCtx, val: packSigned(int32(int64(src[x]) - int64(src[x-1])))}
				}
				for y := 1; y < h; y++ {
					rowOff := y * w
					prevOff := rowOff - w
					for x := range w {
						dst[rowOff+x] = entropyToken{ctx: lCtx, val: packSigned(int32(int64(src[rowOff+x]) - int64(src[prevOff+x])))}
					}
				}
				if keepRec {
					return rec
				}
				return nil
			case 5:
				dst[0] = entropyToken{ctx: lCtx, val: packSigned(src[0])}
				for x := 1; x < w; x++ {
					dst[x] = entropyToken{ctx: lCtx, val: packSigned(int32(int64(src[x]) - int64(src[x-1])))}
				}
				for y := 1; y < h; y++ {
					rowOff := y * w
					prevOff := rowOff - w
					dst[rowOff] = entropyToken{ctx: lCtx, val: packSigned(int32(int64(src[rowOff]) - int64(src[prevOff])))}
					for x := 1; x < w; x++ {
						wv := int64(src[rowOff+x-1])
						nv := int64(src[prevOff+x])
						nwv := int64(src[prevOff+x-1])
						pv := clamp64(wv+nv-nwv, min(wv, nv), max(wv, nv))
						dst[rowOff+x] = entropyToken{ctx: lCtx, val: packSigned(int32(int64(src[rowOff+x]) - pv))}
					}
				}
				if keepRec {
					return rec
				}
				return nil
			}
		}
		for y := range h {
			if wst != nil && y > 0 {
				wst.nextRow()
			}
			rowOff := y * w
			interiorY := y >= 2
			for x := range w {
				var wv, nv, nwv, nev, nnv, neev, wwv int64
				if interiorY && x >= 2 && x+2 < w {
					wv = int64(rec[rowOff+x-1])
					nv = int64(rec[rowOff-w+x])
					nwv = int64(rec[rowOff-w+x-1])
					nev = int64(rec[rowOff-w+x+1])
					nnv = int64(rec[rowOff-2*w+x])
					neev = int64(rec[rowOff-w+x+2])
					wwv = int64(rec[rowOff+x-2])
				} else {
					wv, nv, nwv, nev, nnv, neev, wwv = modNeighbors(rec, w, x, y)
				}
				var wpPred int64
				if wst != nil {
					wpPred, _ = wst.predict(x, y, wv, nv, nwv, nev, nnv)
				}
				predVal := modPredict(pred, wv, nv, nwv, nev, nnv, neev, wwv, wpPred)
				rawDiff := int64(src[rowOff+x]) - predVal - off
				var qDiff32 int32
				var recVal int32
				if allLossless {
					qDiff32 = int32(rawDiff)
					recVal = src[rowOff+x]
				} else if mul <= 1 {
					qDiff32 = int32(rawDiff)
					recVal = int32(predVal + int64(qDiff32) + off)
					rec[rowOff+x] = recVal
				} else {
					var qDiff int64
					if rawDiff >= 0 {
						qDiff = (rawDiff + mul/2) / mul
					} else {
						qDiff = -((-rawDiff + mul/2) / mul)
					}
					qDiff32 = int32(clamp64(qDiff, math.MinInt32, math.MaxInt32))
					recVal = int32(predVal + int64(qDiff32)*mul + off)
					rec[rowOff+x] = recVal
				}
				if wst != nil {
					wst.update(x, int64(recVal))
				}
				dst[rowOff+x] = entropyToken{ctx: lCtx, val: packSigned(qDiff32)}
			}
		}
		if keepRec {
			return rec
		}
		return nil
	}
	needProp8 := (propMask & (1 << 8)) != 0
	needNE := usesWP || (propMask&(1<<12)) != 0 || (predMask&((1<<7)|(1<<12)|(1<<13))) != 0
	needNN := usesWP || (propMask&(1<<13)) != 0 || (predMask&(1<<13)) != 0
	needNEE := (predMask & (1 << 13)) != 0
	needWW := (propMask&(1<<14)) != 0 || (predMask&((1<<9)|(1<<13))) != 0
	for y := range h {
		if wst != nil && y > 0 {
			wst.nextRow()
		}
		prop2 := int32(y)
		rowOff := y * w
		interiorY := y >= 2
		var prevProp9 int64
		for x := range w {
			var wv, nv, nwv, nev, nnv, neev, wwv int64
			if interiorY && x >= 2 && x+2 < w {
				wv = int64(rec[rowOff+x-1])
				nv = int64(rec[rowOff-w+x])
				nwv = int64(rec[rowOff-w+x-1])
				if needNE {
					nev = int64(rec[rowOff-w+x+1])
				}
				if needNN {
					nnv = int64(rec[rowOff-2*w+x])
				}
				if needNEE {
					neev = int64(rec[rowOff-w+x+2])
				}
				if needWW {
					wwv = int64(rec[rowOff+x-2])
				}
			} else {
				wv, nv, nwv, nev, nnv, neev, wwv = modNeighbors(rec, w, x, y)
			}
			var wpPred int64
			var maxErr int32
			if wst != nil {
				wpPred, maxErr = wst.predict(x, y, wv, nv, nwv, nev, nnv)
			}
			var p8 int32
			if needProp8 {
				curProp9 := wv + nv - nwv
				if x > 0 {
					p8 = int32(wv - prevProp9)
				} else {
					p8 = int32(wv)
				}
				prevProp9 = curProp9
			}
			idx := uint32(0)
			for {
				nd := &localNodes[idx]
				p := nd.property
				if p < 0 {
					break
				}
				var pv int32
				switch p {
				case 2:
					pv = prop2
				case 3:
					pv = int32(x)
				case 4:
					pv = absInt32Safe(nv)
				case 5:
					pv = absInt32Safe(wv)
				case 6:
					pv = int32(nv)
				case 7:
					pv = int32(wv)
				case 8:
					pv = p8
				case 9:
					pv = int32(wv + nv - nwv)
				case 10:
					pv = int32(wv - nwv)
				case 11:
					pv = int32(nwv - nv)
				case 12:
					pv = int32(nv - nev)
				case 13:
					pv = int32(nv - nnv)
				case 14:
					pv = int32(wv - wwv)
				case 15:
					pv = maxErr
				default:
					ri := int(p-16) >> 2
					if ri < len(prevRefs) {
						pd := recChans[prevRefs[ri]]
						rC := int64(pd[rowOff+x])
						sub := (p - 16) & 3
						if sub == 0 {
							pv = absInt32Safe(rC)
						} else if sub == 1 {
							pv = int32(rC)
						} else {
							var rW, rN, rNW int64
							if x > 0 {
								rW = int64(pd[rowOff+x-1])
							}
							if y > 0 {
								rN = int64(pd[(y-1)*w+x])
							} else {
								rN = rW
							}
							if x > 0 && y > 0 {
								rNW = int64(pd[(y-1)*w+x-1])
							} else {
								rNW = rW
							}
							rG := clamp64(rW+rN-rNW, min(rW, rN), max(rW, rN))
							if sub == 2 {
								pv = absInt32Safe(rC - rG)
							} else {
								pv = int32(rC - rG)
							}
						}
					}
				}
				if pv > nd.value {
					idx = nd.left
				} else {
					idx = nd.right
				}
			}
			ln := &localNodes[idx]
			predVal := modPredict(ln.predictor, wv, nv, nwv, nev, nnv, neev, wwv, wpPred)
			rawDiff := int64(src[rowOff+x]) - predVal - int64(ln.offset)
			var qDiff32 int32
			var recVal int32
			if allLossless {
				qDiff32 = int32(rawDiff)
				recVal = src[rowOff+x]
			} else {
				mul := int64(ln.multiplier)
				if mul <= 1 {
					qDiff32 = int32(rawDiff)
					recVal = int32(predVal + int64(qDiff32) + int64(ln.offset))
				} else {
					var qDiff int64
					if rawDiff >= 0 {
						qDiff = (rawDiff + mul/2) / mul
					} else {
						qDiff = -((-rawDiff + mul/2) / mul)
					}
					qDiff32 = int32(clamp64(qDiff, math.MinInt32, math.MaxInt32))
					recVal = int32(predVal + int64(qDiff32)*mul + int64(ln.offset))
				}
				rec[rowOff+x] = recVal
			}
			if wst != nil {
				wst.update(x, int64(recVal))
			}
			dst[rowOff+x] = entropyToken{ctx: uint16(ln.ctx), val: packSigned(qDiff32)}
		}
	}
	if keepRec {
		return rec
	}
	return nil
}

// collectModularTokensInto 使用给定MA决策树对前numCh个通道并发或顺序收集有序熵令牌，并写入可选预分配目标切片
// 入参: mi 待编码的Modular图像, numCh 需编码的通道数, nodes 层序MA决策树节点列表, streamIdx 当前子流索引, outBuf 可选池化令牌容器（非空时直接写入）, workers 并发工作Goroutine数量（<=0按GOMAXPROCS自动选择）
// 返回: []entropyToken 收集得到的熵令牌切片, uint32 参与编码通道的最大宽度
func collectModularTokensInto(mi *modularImage, numCh int, nodes []maNode, streamIdx int, outBuf *modTokenBuf, workers int) ([]entropyToken, uint32) {
	allLossless := true
	maxProp := int32(15)
	for _, nd := range nodes {
		if nd.property < 0 && nd.multiplier > 1 {
			allLossless = false
		}
		if nd.property > maxProp {
			maxProp = nd.property
		}
	}
	needPrev := maxProp >= 16
	chOff := make([]int, numCh)
	totalPix := 0
	maxW := uint32(0)
	activeCh := 0
	for i := range numCh {
		chOff[i] = totalPix
		ch := &mi.channels[i]
		if ch.w == 0 || ch.h == 0 {
			continue
		}
		activeCh++
		totalPix += ch.w * ch.h
		if uint32(ch.w) > maxW {
			maxW = uint32(ch.w)
		}
	}
	var tokens []entropyToken
	if outBuf != nil {
		tokens = outBuf.data[:totalPix]
	} else {
		tokens = make([]entropyToken, totalPix)
	}
	if totalPix == 0 {
		return tokens, maxW
	}
	var recChans [][]int32
	if needPrev {
		recChans = make([][]int32, numCh)
		if allLossless {
			for i := range numCh {
				recChans[i] = mi.channels[i].data
			}
		}
	}
	nw := normalizeWorkers(workers)
	canParallel := (allLossless || !needPrev) && activeCh > 1 && totalPix >= 32768 && nw > 1
	if canParallel {
		parCh := make([]int, 0, activeCh)
		for chIdx := range numCh {
			ch := &mi.channels[chIdx]
			if ch.w*ch.h > 0 {
				parCh = append(parCh, chIdx)
			}
		}
		lim := min(nw, len(parCh))
		var next atomic.Int64
		var wg sync.WaitGroup
		wg.Add(lim - 1)
		runCh := func() {
			for {
				i := int(next.Add(1) - 1)
				if i >= len(parCh) {
					break
				}
				ci := parCh[i]
				ch := &mi.channels[ci]
				pix := ch.w * ch.h
				dst := tokens[chOff[ci] : chOff[ci]+pix]
				collectModularChannelTokens(mi, ci, streamIdx, nodes, allLossless, false, recChans, dst)
			}
		}
		for range lim - 1 {
			go func() {
				runCh()
				wg.Done()
			}()
		}
		runCh()
		wg.Wait()
		return tokens, maxW
	}
	for chIdx := range numCh {
		ch := &mi.channels[chIdx]
		pix := ch.w * ch.h
		if pix == 0 {
			continue
		}
		dst := tokens[chOff[chIdx] : chOff[chIdx]+pix]
		keepRec := needPrev && !allLossless
		r := collectModularChannelTokens(mi, chIdx, streamIdx, nodes, allLossless, keepRec, recChans, dst)
		if keepRec {
			recChans[chIdx] = r
		}
	}
	return tokens, maxW
}

// writeModularTransform 将单个RCT、Palette或Squeeze变换头按JXL语法写入位写入器
// 入参: bw 目标位写入器, tr 待写入的变换描述
// 返回: error 写入错误
func writeModularTransform(bw *bitWriter, tr modularTransform) error {
	bw.writeBits(uint64(tr.id), 2)
	if tr.id != modTransformSqueeze {
		if err := bw.writeU32(uint32(tr.beginC), 0, 3, 8, 6, 72, 10, 1096, 13); err != nil {
			return err
		}
	}
	switch tr.id {
	case modTransformRCT:
		return bw.writeU32(uint32(tr.rctType), 6, 0, 0, 2, 2, 4, 10, 6)
	case modTransformPalette:
		if err := bw.writeU32(uint32(tr.numC), 1, 0, 3, 0, 4, 0, 1, 13); err != nil {
			return err
		}
		if err := bw.writeU32(uint32(tr.nbColours), 0, 8, 256, 10, 1280, 12, 5376, 16); err != nil {
			return err
		}
		if err := bw.writeU32(uint32(tr.nbDeltas), 0, 0, 1, 8, 257, 10, 1281, 16); err != nil {
			return err
		}
		bw.writeBits(uint64(tr.dPred), 4)
	case modTransformSqueeze:
		if err := bw.writeU32(uint32(len(tr.sp)), 0, 0, 1, 4, 9, 6, 41, 8); err != nil {
			return err
		}
		for _, p := range tr.sp {
			bw.writeBool(p.horizontal)
			bw.writeBool(p.inPlace)
			if err := bw.writeU32(uint32(p.beginC), 0, 3, 8, 6, 72, 10, 1096, 13); err != nil {
				return err
			}
			if err := bw.writeU32(uint32(p.numC), 1, 0, 2, 0, 3, 0, 4, 4); err != nil {
				return err
			}
		}
	}
	return nil
}

// encodeModularChannelsBody 写入Modular子流头、变换序列、决策树与前numCh个通道的预测残差熵流
// 入参: bw 目标位写入器, mi 已应用正向变换的Modular图像, transforms 待写入的变换序列, numCh 需在当前子流编码的通道数量, rootCount Squeeze分解前的原始通道数, usedPalette 是否应用了调色板变换, usedSqueeze 是否应用了Squeeze变换, cfg Modular编码配置
// 返回: error 编码或写入错误
func encodeModularChannelsBody(bw *bitWriter, mi *modularImage, transforms []modularTransform, numCh, rootCount int, usedPalette, usedSqueeze bool, cfg modularEncodeConfig) error {
	bw.writeBool(false)
	bw.writeBool(true)
	if err := bw.writeU32(uint32(len(transforms)), 0, 0, 1, 0, 2, 4, 18, 8); err != nil {
		return err
	}
	for _, tr := range transforms {
		if err := writeModularTransform(bw, tr); err != nil {
			return err
		}
	}
	activeCh := 0
	for i := range numCh {
		if mi.channels[i].w > 0 && mi.channels[i].h > 0 {
			activeCh++
		}
	}
	if activeCh == 0 {
		return nil
	}
	preds := make([]uint8, numCh)
	qSteps := make([]int32, numCh)
	for i := range numCh {
		if i < mi.nbMetaChannels {
			preds[i] = 1
			qSteps[i] = 1
			continue
		}
		if usedSqueeze {
			if i < mi.nbMetaChannels+rootCount {
				preds[i] = 5
			} else {
				preds[i] = 0
			}
			if mi.channels[i].quantStep > 1 {
				qSteps[i] = mi.channels[i].quantStep
			} else {
				qSteps[i] = 1
			}
			continue
		}
		if usedPalette {
			preds[i] = 1
			qSteps[i] = 1
			continue
		}
		if cfg.useWP {
			preds[i] = 6
		} else {
			preds[i] = cfg.predictor
		}
		if mi.channels[i].quantStep > 1 {
			qSteps[i] = mi.channels[i].quantStep
		} else {
			qSteps[i] = 1
		}
	}
	allowWP := cfg.useWP && !usedSqueeze && !usedPalette
	dataDriven := cfg.useMultiLeafMA && !usedPalette
	nodes, numLeaves := flattenMATreeBuildNode(buildChannelSubtreeMerged(mi, numCh, preds, qSteps, allowWP, dataDriven, cfg))
	writeMATree(bw, nodes)
	totalPix := 0
	for i := range numCh {
		ch := &mi.channels[i]
		if ch.w > 0 && ch.h > 0 {
			totalPix += ch.w * ch.h
		}
	}
	tokBuf := getModTokenBuf(totalPix)
	defer putModTokenBuf(tokBuf)
	tokens, maxW := collectModularTokensInto(mi, numCh, nodes, 0, tokBuf, cfg.workers)
	maxTokenVal := uint32(0)
	for _, tk := range tokens {
		if tk.val > maxTokenVal {
			maxTokenVal = tk.val
		}
	}
	msbInToken := uint32(1)
	if maxTokenVal >= 1<<30 {
		msbInToken = 2
	}
	baseCfg := hybridUintConfig{splitExponent: 4, split: 16, msbInToken: msbInToken, lsbInToken: 0}
	initClusters := make([]uint8, numLeaves)
	for i := range numLeaves {
		initClusters[i] = uint8(i % min(numLeaves, 254))
	}
	clusters, numClusters := clusterHistograms(initClusters, [][]entropyToken{tokens}, baseCfg, min(numLeaves, 254))
	configs := make([]hybridUintConfig, numClusters)
	for i := range numClusters {
		configs[i] = baseCfg
	}
	if cfg.useLZ77 {
		return encodeEntropyStreamLZ77(bw, numLeaves, tokens, clusters, configs, maxW, cfg.useANS)
	}
	if cfg.useANS {
		return encodeEntropyStreamANS(bw, numLeaves, tokens, clusters, configs)
	}
	encodeEntropyStreamPrefix(bw, numLeaves, tokens, clusters, configs)
	return nil
}

// prepareModularForwardTransforms 深拷贝通道并按配置依次执行调色板、RCT及多级Squeeze正向变换
// 入参: channels 待编码原始Modular通道切片, cfg Modular编码配置
// 返回: *modularImage 变换后的Modular图像, []modularTransform 已应用的正向变换列表, int 根通道数量, bool 是否启用调色板变换, bool 是否启用Squeeze小波变换
func prepareModularForwardTransforms(channels []modularChannel, cfg modularEncodeConfig) (*modularImage, []modularTransform, int, bool, bool) {
	mi := &modularImage{
		channels: make([]modularChannel, len(channels)),
		wp:       defaultWPParams(),
	}
	quantActive := false
	for i, ch := range channels {
		qs := ch.quantStep
		if qs <= 0 {
			if i < len(cfg.quantSteps) && cfg.quantSteps[i] > 0 {
				qs = cfg.quantSteps[i]
			} else {
				qs = 1
			}
		}
		if qs > 1 {
			quantActive = true
		}
		cp := make([]int32, len(ch.data))
		copy(cp, ch.data)
		mi.channels[i] = modularChannel{w: ch.w, h: ch.h, hshift: ch.hshift, vshift: ch.vshift, quantStep: qs, data: cp}
	}
	var transforms []modularTransform
	usedPalette := false
	if cfg.usePalette && !quantActive && !cfg.useSqueeze {
		maxPal := 256
		if cfg.autoRCT {
			maxPal = 1024
		}
		if palCh, idxCh, tr, ok := tryForwardPalette(mi.channels, maxPal); ok {
			mi.nbMetaChannels = 1
			mi.channels = []modularChannel{palCh, idxCh}
			transforms = append(transforms, tr)
			usedPalette = true
		} else if cfg.useDeltaPalette {
			if palCh, idxCh, tr, ok := tryForwardDeltaPalette(mi.channels, maxPal); ok {
				mi.nbMetaChannels = 1
				mi.channels = []modularChannel{palCh, idxCh}
				transforms = append(transforms, tr)
				usedPalette = true
			}
		}
	}
	if !usedPalette && cfg.useRCT {
		if tr, ok := applyForwardRCT(mi, cfg.autoRCT); ok {
			transforms = append(transforms, tr)
		}
	}
	rootCount := len(mi.channels) - mi.nbMetaChannels
	usedSqueeze := cfg.useSqueeze && !usedPalette && len(mi.channels) > mi.nbMetaChannels && (mi.channels[mi.nbMetaChannels].w > 8 || mi.channels[mi.nbMetaChannels].h > 8)
	if usedSqueeze {
		explicitSP := applyForwardDefaultSqueeze(mi)
		if quantActive {
			applySqueezeBandQuant(mi, rootCount)
		}
		transforms = append(transforms, modularTransform{id: modTransformSqueeze, sp: explicitSP})
	}
	return mi, transforms, rootCount, usedPalette, usedSqueeze
}

// encodeModularSubstreamEx 按完整编码配置对通道执行正向变换、预测残差量化及熵编码并写入子流
// 入参: bw 目标位写入器, channels 待编码Modular通道列表, cfg Modular编码配置
// 返回: error 编码或写入错误
func encodeModularSubstreamEx(bw *bitWriter, channels []modularChannel, cfg modularEncodeConfig) error {
	if len(channels) == 0 {
		return nil
	}
	mi, transforms, rootCount, usedPalette, usedSqueeze := prepareModularForwardTransforms(channels, cfg)
	return encodeModularChannelsBody(bw, mi, transforms, len(mi.channels), rootCount, usedPalette, usedSqueeze, cfg)
}

// encodeModularSubstream 使用简化参数调用encodeModularSubstreamEx编码Modular子流
// 入参: bw 目标位写入器, channels 待编码Modular通道列表, useRCT 是否启用可逆YCoCg颜色变换, predictor 像素预测器编号, useANS 是否启用rANS熵编码
// 返回: error 编码或写入错误
func encodeModularSubstream(bw *bitWriter, channels []modularChannel, useRCT bool, predictor uint8, useANS bool) error {
	return encodeModularSubstreamEx(bw, channels, modularEncodeConfig{
		useRCT:    useRCT,
		predictor: predictor,
		useANS:    useANS,
	})
}

// release 归还决策树持有的叶节点熵解码器对象池缓冲
func (t *maTree) release() {
	if t == nil || t.ed == nil {
		return
	}
	t.ed.release()
	t.ed = nil
}

// releasePoolBufs 将临时Modular子图像从分桶池借出的int32通道缓冲全部归还复用
func (mi *modularImage) releasePoolBufs() {
	for _, b := range mi.poolBufs {
		putModInt32Buf(b)
	}
	mi.poolBufs = nil
}

// nextRow 交换当前行与上一行交织误差缓冲偏移以推进至下一扫描行
func (st *wpState) nextRow() {
	st.curOff, st.prevOff = st.prevOff, st.curOff
}

// wpPredictInnerFast 使用8个全寄存器传参完成内区像素WP加权预测，零栈参数传递且按需跳过最大误差计算
// 入参: xi 带2列边距偏移的横坐标, wv 左邻像素, nv 上邻像素, nwv 左上像素, nev 右上像素, nnv 上两行像素, needMaxErr 为真时计算邻域最大误差
// 返回: int64 放大8倍的加权预测值, int32 邻域最大绝对误差对应的有符号误差值
func (st *wpState) wpPredictInnerFast(xi int, wv, nv, nwv, nev, nnv int64, needMaxErr bool) (int64, int32) {
	cur := st.rows[st.curOff:]
	prev := st.rows[st.prevOff:]
	_ = cur[xi-1]
	_ = prev[xi+1]
	cW := &cur[xi-1]
	cWW := &cur[xi-2]
	pN := &prev[xi]
	pNW := &prev[xi-1]
	pNE := &prev[xi+1]
	w3, n3, nw3, ne3, nn3 := wv<<3, nv<<3, nwv<<3, nev<<3, nnv<<3
	teW, teN, teNW, teNE := int64(cW.err), int64(pN.err), int64(pNW.err), int64(pNE.err)
	p := &st.params
	sp0 := w3 + ne3 - n3
	sp1 := n3 - (((teW + teN + teNE) * p.p1) >> 5)
	sp2 := w3 - (((teW + teN + teNW) * p.p2) >> 5)
	sp3 := n3 - ((teNW*p.p3a + teN*p.p3b + teNE*p.p3c + (nn3-n3)*p.p3d + (nw3-w3)*p.p3e) >> 5)
	st.lastSub[0] = sp0
	st.lastSub[1] = sp1
	st.lastSub[2] = sp2
	st.lastSub[3] = sp3
	es0 := pN.sub[0] + cW.sub[0] + pNW.sub[0] + cWW.sub[0] + pNE.sub[0]
	es1 := pN.sub[1] + cW.sub[1] + pNW.sub[1] + cWW.sub[1] + pNE.sub[1]
	es2 := pN.sub[2] + cW.sub[2] + pNW.sub[2] + cWW.sub[2] + pNE.sub[2]
	es3 := pN.sub[3] + cW.sub[3] + pNW.sub[3] + cWW.sub[3] + pNE.sub[3]
	sh0 := uint(bits.Len64((uint64(es0)+1)|32) - 6)
	w0 := 4 + ((p.w[0] * wpDivLUT[((es0>>sh0)+1)&127]) >> sh0)
	sh1 := uint(bits.Len64((uint64(es1)+1)|32) - 6)
	w1 := 4 + ((p.w[1] * wpDivLUT[((es1>>sh1)+1)&127]) >> sh1)
	sh2 := uint(bits.Len64((uint64(es2)+1)|32) - 6)
	w2 := 4 + ((p.w[2] * wpDivLUT[((es2>>sh2)+1)&127]) >> sh2)
	sh3 := uint(bits.Len64((uint64(es3)+1)|32) - 6)
	w3w := 4 + ((p.w[3] * wpDivLUT[((es3>>sh3)+1)&127]) >> sh3)
	sumWeights := w0 + w1 + w2 + w3w
	shW := uint(bits.Len64(uint64(sumWeights)|31) - 5)
	w0 >>= shW
	w1 >>= shW
	w2 >>= shW
	w3w >>= shW
	sumWeights = w0 + w1 + w2 + w3w
	s := (sumWeights >> 1) - 1 + sp0*w0 + sp1*w1 + sp2*w2 + sp3*w3w
	var pred int64
	if uint64(s+(1<<38)) < (1 << 39) {
		pred = (s * wpDivLUT[sumWeights&127]) >> 24
	} else {
		pred = mulShift24(s, wpDivLUT[sumWeights&127])
	}
	if ((int32(teN) ^ int32(teW)) | (int32(teN) ^ int32(teNW))) <= 0 {
		lo := min(w3, min(n3, ne3))
		hi := max(w3, max(n3, ne3))
		pred = min(max(pred, lo), hi)
	}
	if !needMaxErr {
		return pred, 0
	}
	maxErr := teW
	maxAbs := abs64(teW)
	if a := abs64(teN); a > maxAbs {
		maxErr = teN
		maxAbs = a
	}
	if a := abs64(teNW); a > maxAbs {
		maxErr = teNW
		maxAbs = a
	}
	if a := abs64(teNE); a > maxAbs {
		maxErr = teNE
	}
	return pred, int32(maxErr)
}

// wpFinishPred 基于4个子预测器误差和、邻域误差与预加载邻像素完成加权预测与按需邻域最大误差计算
// 入参: w3 放大8倍左邻像素, n3 放大8倍上邻像素, nw3 放大8倍左上像素, ne3 放大8倍右上像素, nn3 放大8倍上两行像素, teW 左邻误差, teN 上邻误差, teNW 左上误差, teNE 右上误差, es0 子预测器0误差和, es1 子预测器1误差和, es2 子预测器2误差和, es3 子预测器3误差和, needMaxErr 为真时计算邻域最大误差
// 返回: int64 放大8倍的加权预测值, int32 邻域最大绝对误差对应的有符号误差值
func (st *wpState) wpFinishPred(w3, n3, nw3, ne3, nn3, teW, teN, teNW, teNE int64, es0, es1, es2, es3 uint32, needMaxErr bool) (int64, int32) {
	p := &st.params
	sp0 := w3 + ne3 - n3
	sp1 := n3 - (((teW + teN + teNE) * p.p1) >> 5)
	sp2 := w3 - (((teW + teN + teNW) * p.p2) >> 5)
	sp3 := n3 - ((teNW*p.p3a + teN*p.p3b + teNE*p.p3c + (nn3-n3)*p.p3d + (nw3-w3)*p.p3e) >> 5)
	st.lastSub[0] = sp0
	st.lastSub[1] = sp1
	st.lastSub[2] = sp2
	st.lastSub[3] = sp3
	sh0 := uint(bits.Len64((uint64(es0)+1)|32) - 6)
	w0 := 4 + ((p.w[0] * wpDivLUT[((es0>>sh0)+1)&127]) >> sh0)
	sh1 := uint(bits.Len64((uint64(es1)+1)|32) - 6)
	w1 := 4 + ((p.w[1] * wpDivLUT[((es1>>sh1)+1)&127]) >> sh1)
	sh2 := uint(bits.Len64((uint64(es2)+1)|32) - 6)
	w2 := 4 + ((p.w[2] * wpDivLUT[((es2>>sh2)+1)&127]) >> sh2)
	sh3 := uint(bits.Len64((uint64(es3)+1)|32) - 6)
	w3w := 4 + ((p.w[3] * wpDivLUT[((es3>>sh3)+1)&127]) >> sh3)
	sumWeights := w0 + w1 + w2 + w3w
	shW := uint(bits.Len64(uint64(sumWeights)|31) - 5)
	w0 >>= shW
	w1 >>= shW
	w2 >>= shW
	w3w >>= shW
	sumWeights = w0 + w1 + w2 + w3w
	s := (sumWeights >> 1) - 1 + sp0*w0 + sp1*w1 + sp2*w2 + sp3*w3w
	var pred int64
	if uint64(s+(1<<38)) < (1 << 39) {
		pred = (s * wpDivLUT[sumWeights&127]) >> 24
	} else {
		pred = mulShift24(s, wpDivLUT[sumWeights&127])
	}
	if ((int32(teN) ^ int32(teW)) | (int32(teN) ^ int32(teNW))) <= 0 {
		lo := min(w3, min(n3, ne3))
		hi := max(w3, max(n3, ne3))
		if pred < lo {
			pred = lo
		} else if pred > hi {
			pred = hi
		}
	}
	st.lastPred = pred
	if !needMaxErr {
		return pred, 0
	}
	maxErr := teW
	maxAbs := abs64(teW)
	if a := abs64(teN); a > maxAbs {
		maxErr = teN
		maxAbs = a
	}
	if a := abs64(teNW); a > maxAbs {
		maxErr = teNW
		maxAbs = a
	}
	if a := abs64(teNE); a > maxAbs {
		maxErr = teNE
	}
	return pred, int32(maxErr)
}

// predictInner 对安全内区像素（y>0且2<=x<w-1）执行零边界分支与4路展开的加权预测
// 入参: x 像素横坐标, wv 左侧邻像素, nv 上方邻像素, nwv 左上邻像素, nev 右上邻像素, nnv 上两行邻像素
// 返回: int64 放大8倍的加权预测值, int32 邻域最大绝对误差对应的有符号误差值
func (st *wpState) predictInner(x int, wv, nv, nwv, nev, nnv int64) (int64, int32) {
	xi := x + 2
	cur := st.rows[st.curOff:]
	prev := st.rows[st.prevOff:]
	cW := &cur[xi-1]
	cWW := &cur[xi-2]
	pN := &prev[xi]
	pNW := &prev[xi-1]
	pNE := &prev[xi+1]
	es0 := pN.sub[0] + cW.sub[0] + pNW.sub[0] + cWW.sub[0] + pNE.sub[0]
	es1 := pN.sub[1] + cW.sub[1] + pNW.sub[1] + cWW.sub[1] + pNE.sub[1]
	es2 := pN.sub[2] + cW.sub[2] + pNW.sub[2] + cWW.sub[2] + pNE.sub[2]
	es3 := pN.sub[3] + cW.sub[3] + pNW.sub[3] + cWW.sub[3] + pNE.sub[3]
	return st.wpFinishPred(wv<<3, nv<<3, nwv<<3, nev<<3, nnv<<3, int64(cW.err), int64(pN.err), int64(pNW.err), int64(pNE.err), es0, es1, es2, es3, true)
}

// predict 基于四个子预测器的历史误差加权计算当前像素的8倍定点预测值及邻域最大误差
// 入参: x 像素横坐标, y 像素纵坐标, wv 左侧邻像素, nv 上方邻像素, nwv 左上邻像素, nev 右上邻像素, nnv 上两行邻像素
// 返回: int64 放大8倍的加权预测值, int32 邻域最大绝对误差对应的有符号误差值
func (st *wpState) predict(x, y int, wv, nv, nwv, nev, nnv int64) (int64, int32) {
	if y > 0 && x >= 2 && x+1 < st.w {
		return st.predictInner(x, wv, nv, nwv, nev, nnv)
	}
	xi := x + 2
	cur := st.rows[st.curOff:]
	prev := st.rows[st.prevOff:]
	var teW, teN, teNW, teNE int64
	var eN, eW, eNW, eWW, eNE [4]uint32
	if x > 0 {
		cW := &cur[xi-1]
		teW = int64(cW.err)
		eW = cW.sub
		if x > 1 {
			eWW = cur[xi-2].sub
		}
	}
	if y > 0 {
		pN := &prev[xi]
		teN = int64(pN.err)
		eN = pN.sub
		if x > 0 {
			pNW := &prev[xi-1]
			teNW = int64(pNW.err)
			eNW = pNW.sub
		} else {
			teNW = teN
			eNW = eN
		}
		if x+1 < st.w {
			pNE := &prev[xi+1]
			teNE = int64(pNE.err)
			eNE = pNE.sub
		} else {
			teNE = teN
			eNE = eN
		}
	}
	es0 := eN[0] + eW[0] + eNW[0] + eWW[0] + eNE[0]
	es1 := eN[1] + eW[1] + eNW[1] + eWW[1] + eNE[1]
	es2 := eN[2] + eW[2] + eNW[2] + eWW[2] + eNE[2]
	es3 := eN[3] + eW[3] + eNW[3] + eWW[3] + eNE[3]
	if x == st.w-1 {
		es0 += eW[0]
		es1 += eW[1]
		es2 += eW[2]
		es3 += eW[3]
	}
	return st.wpFinishPred(wv<<3, nv<<3, nwv<<3, nev<<3, nnv<<3, teW, teN, teNW, teNE, es0, es1, es2, es3, true)
}

// update 根据当前像素真实值使用无分支位运算更新主预测器与四个子预测器的交织行误差缓冲
// 入参: x 像素横坐标, trueVal 当前像素真实样本值
func (st *wpState) update(x int, trueVal int64) {
	v3 := trueVal << 3
	dst := &st.rows[st.curOff+x+2]
	dst.err = int32(st.lastPred - v3)
	d0 := st.lastSub[0] - v3
	m0 := d0 >> 63
	dst.sub[0] = uint32(((d0 ^ m0) - m0 + 3) >> 3)
	d1 := st.lastSub[1] - v3
	m1 := d1 >> 63
	dst.sub[1] = uint32(((d1 ^ m1) - m1 + 3) >> 3)
	d2 := st.lastSub[2] - v3
	m2 := d2 >> 63
	dst.sub[2] = uint32(((d2 ^ m2) - m2 + 3) >> 3)
	d3 := st.lastSub[3] - v3
	m3 := d3 >> 63
	dst.sub[3] = uint32(((d3 ^ m3) - m3 + 3) >> 3)
}
