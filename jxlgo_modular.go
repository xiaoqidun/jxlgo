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
	"sort"
)

// modTransformRCT、modTransformPalette、modTransformSqueeze定义Modular可逆变换类型标识
const (
	modTransformRCT     = 0
	modTransformPalette = 1
	modTransformSqueeze = 2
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

// wpDivLUT 保存加权预测器使用的定点数倒数查找表
var wpDivLUT = func() [65]int64 {
	var lut [65]int64
	for i := 1; i <= 64; i++ {
		lut[i] = (1 << 24) / int64(i)
	}
	return lut
}()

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

// maTree 表示Modular元自适应决策树及其关联熵解码器与属性元数据
type maTree struct {
	nodes             []maNode
	ed                *entropyDecoder
	usesWP            bool
	hasChOrStreamProp bool
	maxProperty       int32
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
}

// wpState 保存加权预测器逐行扫描期间的误差历史与子预测器状态
type wpState struct {
	params   wpParams
	w        int
	errRow   [2][]int32
	subErr   [4][2][]uint32
	curRow   int
	prevRow  int
	lastPred int64
	lastSub  [4]int64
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

// decodeMATree 从位读取器解码Modular元自适应决策树结构并初始化叶节点熵解码器
// 入参: br 源位读取器, maxNodes 允许的最大树节点总数
// 返回: *maTree 解码完成的决策树, error 解码或结构校验错误
func decodeMATree(br *bitReader, maxNodes int) (*maTree, error) {
	edTree, err := newEntropyDecoder(br, 6)
	if err != nil {
		return nil, err
	}
	if sym, ok := edTree.singleSymbol(1); ok && sym > 0 {
		return nil, formatErr("modular", "degenerate infinite MA tree")
	}
	var nodes []maNode
	depths := []uint16{0}
	ctxID := uint32(0)
	nodesLeft := 1
	usesWP := false
	hasChOrStreamProp := false
	maxProp := int32(-1)
	for nodesLeft > 0 {
		if len(nodes)+nodesLeft > maxNodes {
			return nil, formatErr("modular", "MA tree node count excessive")
		}
		curIdx := len(nodes)
		curDepth := depths[curIdx]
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
			if curDepth >= 2048 {
				return nil, formatErr("modular", "MA tree height exceeds limit")
			}
			if prop > maxProp {
				maxProp = prop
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
			depths = append(depths, curDepth+1, curDepth+1)
			nodesLeft += 2
		} else {
			pred, err := edTree.readUint(br, 2)
			if err != nil {
				return nil, err
			}
			if pred > 13 {
				return nil, formatErrf("modular", "invalid predictor %d", pred)
			}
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
		for len(stack) > 0 {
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
	edData, err := newEntropyDecoder(br, numLeaves)
	if err != nil {
		return nil, err
	}
	return &maTree{
		nodes:             nodes,
		ed:                edData,
		usesWP:            usesWP,
		hasChOrStreamProp: hasChOrStreamProp,
		maxProperty:       maxProp,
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
		if uint64(palW)*uint64(tr.numC) > 1<<24 {
			return formatErr("modular", "Palette meta channel size excessive")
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
			if len(mi.channels)+p.numC > 16384 {
				return formatErr("modular", "Squeeze channel count excessive")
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

// newWPState 按指定参数与通道宽度初始化加权预测器行缓冲状态
// 入参: params 加权预测器参数, width 通道行宽
// 返回: *wpState 初始化完成的加权预测器状态
func newWPState(params wpParams, width int) *wpState {
	st := &wpState{params: params, w: width, curRow: 0, prevRow: 1}
	st.errRow[0] = make([]int32, width)
	st.errRow[1] = make([]int32, width)
	for i := range 4 {
		st.subErr[i][0] = make([]uint32, width)
		st.subErr[i][1] = make([]uint32, width)
	}
	return st
}

// nextRow 交换当前行与上一行误差缓冲索引以推进至下一扫描行
func (st *wpState) nextRow() {
	st.curRow, st.prevRow = st.prevRow, st.curRow
}

// predict 基于四个子预测器的历史误差加权计算当前像素的8倍定点预测值及邻域最大误差
// 入参: x 像素横坐标, y 像素纵坐标, wv 左侧邻像素, nv 上方邻像素, nwv 左上邻像素, nev 右上邻像素, nnv 上两行邻像素
// 返回: int64 放大8倍的加权预测值, int32 邻域最大绝对误差对应的有符号误差值
func (st *wpState) predict(x, y int, wv, nv, nwv, nev, nnv int64) (int64, int32) {
	w3 := wv << 3
	n3 := nv << 3
	nw3 := nwv << 3
	ne3 := nev << 3
	nn3 := nnv << 3
	curErr := st.errRow[st.curRow]
	prevErr := st.errRow[st.prevRow]
	var teW, teN, teNW, teNE int64
	var errSums [4]uint32
	if y > 0 && x >= 2 && x+1 < st.w {
		teW = int64(curErr[x-1])
		teN = int64(prevErr[x])
		teNW = int64(prevErr[x-1])
		teNE = int64(prevErr[x+1])
		for i := range 4 {
			pr := st.subErr[i][st.prevRow]
			cr := st.subErr[i][st.curRow]
			errSums[i] = pr[x] + cr[x-1] + pr[x-1] + cr[x-2] + pr[x+1]
		}
	} else {
		if x > 0 {
			teW = int64(curErr[x-1])
		}
		if y > 0 {
			teN = int64(prevErr[x])
			if x > 0 {
				teNW = int64(prevErr[x-1])
			} else {
				teNW = teN
			}
			if x+1 < st.w {
				teNE = int64(prevErr[x+1])
			} else {
				teNE = teN
			}
		}
		for i := range 4 {
			var eN, eW, eNW, eWW, eNE uint32
			if y > 0 {
				pr := st.subErr[i][st.prevRow]
				eN = pr[x]
				if x > 0 {
					eNW = pr[x-1]
				} else {
					eNW = eN
				}
				if x+1 < st.w {
					eNE = pr[x+1]
				} else {
					eNE = eN
				}
			}
			if x > 0 {
				cr := st.subErr[i][st.curRow]
				eW = cr[x-1]
				if x > 1 {
					eWW = cr[x-2]
				}
			}
			es := eN + eW + eNW + eWW + eNE
			if x == st.w-1 {
				es += eW
			}
			errSums[i] = es
		}
	}
	p := &st.params
	sp0 := w3 + ne3 - n3
	sp1 := n3 - (((teW + teN + teNE) * p.p1) >> 5)
	sp2 := w3 - (((teW + teN + teNW) * p.p2) >> 5)
	sp3 := n3 - ((teNW*p.p3a + teN*p.p3b + teNE*p.p3c + (nn3-n3)*p.p3d + (nw3-w3)*p.p3e) >> 5)
	st.lastSub[0] = sp0
	st.lastSub[1] = sp1
	st.lastSub[2] = sp2
	st.lastSub[3] = sp3
	var weights [4]int64
	var sumWeights int64
	for i := range 4 {
		errSum := errSums[i]
		shift := 0
		if errSum > 31 {
			shift = bits.Len64(uint64(errSum)+1) - 6
		}
		denom := int64((errSum >> shift) + 1)
		weights[i] = 4 + ((p.w[i] * wpDivLUT[denom]) >> shift)
		sumWeights += weights[i]
	}
	logWeight := bits.Len64(uint64(sumWeights))
	if logWeight > 5 {
		sh := uint(logWeight - 5)
		sumWeights = 0
		for i := range 4 {
			weights[i] >>= sh
			sumWeights += weights[i]
		}
	}
	s := (sumWeights >> 1) - 1 + sp0*weights[0] + sp1*weights[1] + sp2*weights[2] + sp3*weights[3]
	pred := mulShift24(s, wpDivLUT[sumWeights])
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
	maxErr := teW
	if abs64(teN) > abs64(maxErr) {
		maxErr = teN
	}
	if abs64(teNW) > abs64(maxErr) {
		maxErr = teNW
	}
	if abs64(teNE) > abs64(maxErr) {
		maxErr = teNE
	}
	return pred, int32(maxErr)
}

// update 根据当前像素真实值更新主预测器与四个子预测器的行误差缓冲
// 入参: x 像素横坐标, trueVal 当前像素真实样本值
func (st *wpState) update(x int, trueVal int64) {
	v3 := trueVal << 3
	st.errRow[st.curRow][x] = int32(st.lastPred - v3)
	for i := range 4 {
		d := st.lastSub[i] - v3
		if d < 0 {
			d = -d
		}
		st.subErr[i][st.curRow][x] = uint32((d + 3) >> 3)
	}
}

// abs64 计算64位有符号整数的绝对值
// 入参: v 输入整数
// 返回: int64 非负绝对值
func abs64(v int64) int64 {
	if v < 0 {
		return -v
	}
	return v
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

// filterMATree 依据单通道恒定的通道索引与子流索引静态裁剪MA决策树以消除无关分支与WP状态开销
// 入参: nodes 原始MA决策树节点切片, chIdx 当前通道索引, streamIdx 当前子流索引
// 返回: []maNode 裁剪后的局部子树节点切片, bool 局部子树是否使用加权预测器, int32 局部子树最大属性编号
func filterMATree(nodes []maNode, chIdx, streamIdx int32) ([]maNode, bool, int32) {
	if len(nodes) == 0 {
		return nil, false, -1
	}
	var out []maNode
	var usesWP bool
	maxProp := int32(-1)
	var build func(idx uint32) uint32
	build = func(idx uint32) uint32 {
		for int(idx) < len(nodes) {
			n := nodes[idx]
			if n.property < 0 {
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
	return out, usesWP, maxProp
}

// decodeModularChannel 使用元自适应决策树与熵解码器逐像素解码单个Modular通道
// 入参: br 源位读取器, mi 所属Modular图像, chIdx 目标通道索引, tree 元自适应决策树, streamIdx 当前子流索引, wp 加权预测器参数
// 返回: error 解码错误
func decodeModularChannel(br *bitReader, mi *modularImage, chIdx int, tree *maTree, streamIdx int, wp wpParams) error {
	ch := &mi.channels[chIdx]
	w, h := ch.w, ch.h
	if ch.data == nil {
		ch.data = make([]int32, w*h)
	}
	var nodes []maNode
	var localUsesWP bool
	var localMaxProp int32
	if !tree.hasChOrStreamProp || len(tree.nodes) <= 1 {
		nodes = tree.nodes
		localUsesWP = tree.usesWP
		localMaxProp = tree.maxProperty
	} else {
		nodes, localUsesWP, localMaxProp = filterMATree(tree.nodes, int32(chIdx), int32(streamIdx))
	}
	ed := tree.ed
	if len(nodes) == 1 && nodes[0].property < 0 && nodes[0].predictor != 6 {
		ln := nodes[0]
		pred := ln.predictor
		ctx := int(ln.ctx)
		mul := int64(ln.multiplier)
		off := int64(ln.offset)
		data := ch.data
		for y := range h {
			rowOff := y * w
			for x := range w {
				u, err := ed.readUint(br, ctx)
				if err != nil {
					return err
				}
				diff := int64(unpackSigned(u))*mul + off
				var p int64
				if pred != 0 {
					wv, nv, nwv, nev, nnv, neev, wwv := modNeighbors(data, w, x, y)
					p = modPredict(pred, wv, nv, nwv, nev, nnv, neev, wwv, 0)
				}
				data[rowOff+x] = int32(diff + p)
			}
		}
		ch.decoded = true
		return nil
	}
	var prevRefs []int
	if localMaxProp >= 16 {
		minRef := mi.nbMetaChannels
		if chIdx < mi.nbMetaChannels {
			minRef = 0
		}
		for j := chIdx - 1; j >= minRef; j-- {
			pj := &mi.channels[j]
			if pj.decoded && len(pj.data) >= w*h && pj.w == w && pj.h == h && pj.hshift == ch.hshift && pj.vshift == ch.vshift {
				prevRefs = append(prevRefs, j)
			}
		}
	}
	propLen := max(16+len(prevRefs)*4, int(localMaxProp)+1)
	props := make([]int32, propLen)
	var wst *wpState
	if localUsesWP {
		wst = newWPState(wp, w)
	}
	data := ch.data
	for y := range h {
		if wst != nil && y > 0 {
			wst.nextRow()
		}
		props[2] = int32(y)
		rowOff := y * w
		curRow := data[rowOff : rowOff+w]
		var prevRow, prev2Row []int32
		if y > 0 {
			prevRow = data[rowOff-w : rowOff]
		}
		if y > 1 {
			prev2Row = data[rowOff-2*w : rowOff-w]
		}
		var prevProp9 int64
		for x := range w {
			props[3] = int32(x)
			var wv, nv, nwv, nev, nnv, neev, wwv int64
			if y >= 2 && x >= 2 && x+2 < w {
				wv = int64(curRow[x-1])
				wwv = int64(curRow[x-2])
				nv = int64(prevRow[x])
				nwv = int64(prevRow[x-1])
				nev = int64(prevRow[x+1])
				neev = int64(prevRow[x+2])
				nnv = int64(prev2Row[x])
			} else {
				wv, nv, nwv, nev, nnv, neev, wwv = modNeighbors(data, w, x, y)
			}
			var wpPred int64
			var maxErr int32
			if wst != nil {
				wpPred, maxErr = wst.predict(x, y, wv, nv, nwv, nev, nnv)
			}
			curProp9 := wv + nv - nwv
			props[4] = absInt32Safe(nv)
			props[5] = absInt32Safe(wv)
			props[6] = int32(nv)
			props[7] = int32(wv)
			if x > 0 {
				props[8] = int32(wv - prevProp9)
			} else {
				props[8] = int32(wv)
			}
			props[9] = int32(curProp9)
			props[10] = int32(wv - nwv)
			props[11] = int32(nwv - nv)
			props[12] = int32(nv - nev)
			props[13] = int32(nv - nnv)
			props[14] = int32(wv - wwv)
			props[15] = maxErr
			prevProp9 = curProp9
			if len(prevRefs) > 0 {
				k := 16
				for _, j := range prevRefs {
					pd := mi.channels[j].data
					rC := int64(pd[rowOff+x])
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
					props[k] = absInt32Safe(rC)
					props[k+1] = int32(rC)
					props[k+2] = absInt32Safe(rC - rG)
					props[k+3] = int32(rC - rG)
					k += 4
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
			u, err := ed.readUint(br, int(ln.ctx))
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
		}
	}
	ch.decoded = true
	return nil
}

// decodeModularSubstream 解析并解码单个Modular子流的变换头、决策树与通道数据，并按需执行逆变换
// 入参: br 源位读取器, mi 目标Modular图像, globalTree 可选全局元自适应决策树, streamIdx 子流索引, maxDim 仅解码宽高不超过该阈值的通道，0表示不限, doInverse 解码后是否立即执行逆变换
// 返回: error 解码或逆变换错误
func decodeModularSubstream(br *bitReader, mi *modularImage, globalTree *maTree, streamIdx int, maxDim int, doInverse bool) error {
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
			var totalPix uint64
			for _, i := range toDecode {
				ch := &mi.channels[i]
				totalPix += uint64(ch.w) * uint64(ch.h)
			}
			localMax := int(min(uint64(1<<20), totalPix+1024))
			tree, err = decodeMATree(br, localMax)
			if err != nil {
				return err
			}
		}
		if tree == nil {
			return formatErr("modular", "use_global_tree without global tree")
		}
		ed := tree.ed.cloneForStream(maxW)
		localTree := &maTree{
			nodes:             tree.nodes,
			ed:                ed,
			usesWP:            tree.usesWP,
			hasChOrStreamProp: tree.hasChOrStreamProp,
			maxProperty:       tree.maxProperty,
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

// inverseRCT 对Modular图像中的连续三个通道执行可逆颜色逆变换与通道置换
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
	perm := tr.rctType / 7
	typ := tr.rctType % 7
	i0 := perm % 3
	i1 := (perm + 1 + perm/3) % 3
	i2 := (perm + 2 - perm/3) % 3
	for i := range n {
		a := int64(c0[i])
		b := int64(c1[i])
		c := int64(c2[i])
		var d, e, f int64
		if typ == 6 {
			tmp := a - (c >> 1)
			e = c + tmp
			f = tmp - (b >> 1)
			d = f + b
		} else {
			if typ&1 != 0 {
				c += a
			}
			switch typ >> 1 {
			case 1:
				b += a
			case 2:
				b += (a + c) >> 1
			}
			d, e, f = a, b, c
		}
		var v [3]int32
		v[i0] = int32(d)
		v[i1] = int32(e)
		v[i2] = int32(f)
		c0[i] = v[0]
		c1[i] = v[1]
		c2[i] = v[2]
	}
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
	for c := range tr.numC {
		d := make([]int32, w*h)
		var wst *wpState
		if tr.dPred == 6 {
			wst = newWPState(mi.wp, w)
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

// squeezeTendency 根据相邻三个样本的单调趋势计算Squeeze小波预测斜率修正量
// 入参: a 前一位置样本, b 当前均值样本, c 下一位置均值样本
// 返回: int64 趋势修正值
func squeezeTendency(a, b, c int64) int64 {
	if a >= b && b >= c {
		x := (4*a - 3*c - b + 6) / 12
		if x-(x&1) > 2*(a-b) {
			x = 2*(a-b) + 1
		}
		if x+(x&1) > 2*(b-c) {
			x = 2 * (b - c)
		}
		return x
	}
	if a <= b && b <= c {
		x := (4*a - 3*c - b - 6) / 12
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

// horizISqueeze 将水平均值通道与残差通道合成为水平方向两倍宽度的原始通道
// 入参: in1 低频均值通道, in2 水平高频残差通道
// 返回: modularChannel 逆变换还原后的通道
func horizISqueeze(in1, in2 modularChannel) modularChannel {
	w1, w2, h := in1.w, in2.w, in1.h
	outW := w1 + w2
	out := make([]int32, outW*h)
	for y := range h {
		r1 := in1.data[y*w1 : (y+1)*w1]
		r2 := in2.data[y*w2 : (y+1)*w2]
		ro := out[y*outW : (y+1)*outW]
		for x := range w2 {
			avg := int64(r1[x])
			residu := int64(r2[x])
			nextAvg := avg
			if x+1 < w1 {
				nextAvg = int64(r1[x+1])
			}
			left := avg
			if x > 0 {
				left = int64(ro[(x<<1)-1])
			}
			diff := residu + squeezeTendency(left, avg, nextAvg)
			first := avg + diff/2
			ro[2*x] = int32(first)
			ro[2*x+1] = int32(first - diff)
		}
		if w1 > w2 {
			ro[2*w2] = r1[w2]
		}
	}
	hs := in1.hshift
	if hs > 0 {
		hs--
	}
	return modularChannel{w: outW, h: h, hshift: hs, vshift: in1.vshift, decoded: true, data: out}
}

// vertISqueeze 将垂直均值通道与残差通道合成为垂直方向两倍高度的原始通道
// 入参: in1 低频均值通道, in2 垂直高频残差通道
// 返回: modularChannel 逆变换还原后的通道
func vertISqueeze(in1, in2 modularChannel) modularChannel {
	w, h1, h2 := in1.w, in1.h, in2.h
	outH := h1 + h2
	out := make([]int32, w*outH)
	for y := range h2 {
		r1 := in1.data[y*w : (y+1)*w]
		r2 := in2.data[y*w : (y+1)*w]
		ro0 := out[(2*y)*w : (2*y+1)*w]
		ro1 := out[(2*y+1)*w : (2*y+2)*w]
		var r1Next []int32
		if y+1 < h1 {
			r1Next = in1.data[(y+1)*w : (y+2)*w]
		}
		var roTop []int32
		if y > 0 {
			roTop = out[(2*y-1)*w : (2*y)*w]
		}
		for x := range w {
			avg := int64(r1[x])
			residu := int64(r2[x])
			nextAvg := avg
			if r1Next != nil {
				nextAvg = int64(r1Next[x])
			}
			top := avg
			if roTop != nil {
				top = int64(roTop[x])
			}
			diff := residu + squeezeTendency(top, avg, nextAvg)
			first := avg + diff/2
			ro0[x] = int32(first)
			ro1[x] = int32(first - diff)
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

// inverseSqueezeReduced 按逆序执行Squeeze水平与垂直逆变换，minShift大于0时在通道达到目标缩减层级后丢弃剩余高频残差直接保留低分辨率网格
// 入参: mi 目标Modular图像, tr Squeeze变换参数, minShift 目标最小缩减移位（0表示完整逆变换）
// 返回: error 通道索引越界或尺寸不匹配错误
func inverseSqueezeReduced(mi *modularImage, tr *modularTransform, minShift int) error {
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
			if !skipStep {
				if len(in1.data) < in1.w*in1.h || len(in2.data) < in2.w*in2.h {
					return formatErr("modular", "inverse squeeze channel data truncated")
				}
				if p.horizontal {
					if in1.h != in2.h || in1.w < in2.w || in1.w-in2.w > 1 {
						return formatErr("modular", "inverse horizontal squeeze dimensions mismatch")
					}
					mi.channels[c] = horizISqueeze(in1, in2)
				} else {
					if in1.w != in2.w || in1.h < in2.h || in1.h-in2.h > 1 {
						return formatErr("modular", "inverse vertical squeeze dimensions mismatch")
					}
					mi.channels[c] = vertISqueeze(in1, in2)
				}
			}
			mi.channels = append(mi.channels[:r], mi.channels[r+1:]...)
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

// decodeModularLFGroup 解码单个低频分组对应的下采样Modular子通道并写回全局Modular图像
// 入参: br 源位读取器, gmod 全局Modular图像, globalTree 全局元自适应决策树, fh 帧头, lfGroupIdx 当前低频分组索引, numLFGroups 低频分组总数
// 返回: error 解码错误
func decodeModularLFGroup(br *bitReader, gmod *modularImage, globalTree *maTree, fh *frameHeader, lfGroupIdx, numLFGroups int) error {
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
	sub := &modularImage{channels: subChans, wp: defaultWPParams(), bitDepth: gmod.bitDepth}
	streamIdx := 1 + numLFGroups + lfGroupIdx
	if err := decodeModularSubstream(br, sub, globalTree, streamIdx, 0, true); err != nil {
		return err
	}
	if len(sub.channels) != len(origIdxs) {
		return formatErr("modular", "LF group decoded channel count mismatch")
	}
	for k, origIdx := range origIdxs {
		dst := &gmod.channels[origIdx]
		if dst.data == nil {
			dst.data = make([]int32, dst.w*dst.h)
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

// decodeModularGroup 解码指定Pass与分组内的Modular子通道并写回全局Modular图像
// 入参: br 源位读取器, gmod 全局Modular图像, globalTree 全局元自适应决策树, fh 帧头, passIdx 当前Pass索引, groupIdx 分组索引, numGroups 分组总数, numLFGroups 低频分组总数
// 返回: error 解码错误
func decodeModularGroup(br *bitReader, gmod *modularImage, globalTree *maTree, fh *frameHeader, passIdx, groupIdx, numGroups, numLFGroups int) error {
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
	sub := &modularImage{channels: subChans, wp: defaultWPParams(), bitDepth: gmod.bitDepth}
	streamIdx := 1 + 3*numLFGroups + 17 + numGroups*passIdx + groupIdx
	if err := decodeModularSubstream(br, sub, globalTree, streamIdx, 0, true); err != nil {
		return err
	}
	if len(sub.channels) != len(origIdxs) {
		return formatErr("modular", "group decoded channel count mismatch")
	}
	for k, origIdx := range origIdxs {
		dst := &gmod.channels[origIdx]
		if dst.data == nil {
			dst.data = make([]int32, dst.w*dst.h)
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

// rctForwardPixel 按指定类型与通道置换索引对单个像素三通道执行可逆颜色正变换
// 入参: r 首个通道值, g 第二通道值, b 第三通道值, typ RCT子类型（0至6）, i0 首置换索引, i1 次置换索引, i2 末置换索引
// 返回: int64 变换后的第0分量, int64 变换后的第1分量, int64 变换后的第2分量
func rctForwardPixel(r, g, b int64, typ, i0, i1, i2 int) (int64, int64, int64) {
	v := [3]int64{r, g, b}
	d, e, f := v[i0], v[i1], v[i2]
	if typ == 6 {
		bv := d - f
		tmp := f + (bv >> 1)
		c := e - tmp
		a := tmp + (c >> 1)
		return a, bv, c
	}
	c := f
	if typ&1 != 0 {
		c = f - d
	}
	bv := e
	switch typ >> 1 {
	case 1:
		bv = e - d
	case 2:
		avg := (d + f) >> 1
		bv = e - avg
	}
	return d, bv, c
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
	i0 := perm % 3
	i1 := (perm + 1 + perm/3) % 3
	i2 := (perm + 2 - perm/3) % 3
	for i := range n {
		a, bv, c := rctForwardPixel(int64(r[i]), int64(g[i]), int64(b[i]), typ, i0, i1, i2)
		c0[i] = int32(a)
		c1[i] = int32(bv)
		c2[i] = int32(c)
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
	bestType := 0
	bestCost := int64(math.MaxInt64)
	for rt := range 42 {
		perm := rt / 7
		typ := rt % 7
		i0 := perm % 3
		i1 := (perm + 1 + perm/3) % 3
		i2 := (perm + 2 - perm/3) % 3
		var cost int64
		for y := 0; y < h; y += stride {
			row := y * w
			for x := 0; x < w; x += stride {
				idx := row + x
				a, bv, c := rctForwardPixel(int64(r[idx]), int64(g[idx]), int64(b[idx]), typ, i0, i1, i2)
				if x > 0 {
					wa, wb, wc := rctForwardPixel(int64(r[idx-1]), int64(g[idx-1]), int64(b[idx-1]), typ, i0, i1, i2)
					cost += abs64(a-wa) + abs64(bv-wb) + abs64(c-wc)
				}
				if y > 0 {
					na, nb, nc := rctForwardPixel(int64(r[idx-w]), int64(g[idx-w]), int64(b[idx-w]), typ, i0, i1, i2)
					cost += abs64(a-na) + abs64(bv-nb) + abs64(c-nc)
				}
			}
		}
		if cost < bestCost {
			bestCost = cost
			bestType = rt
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

// horizFSqueeze 对单通道执行水平方向Squeeze正向小波分解
// 入参: in 输入Modular通道
// 返回: modularChannel 水平低频均值通道, modularChannel 水平高频残差通道
func horizFSqueeze(in modularChannel) (modularChannel, modularChannel) {
	w, h := in.w, in.h
	w1 := (w + 1) / 2
	w2 := w / 2
	out1 := make([]int32, w1*h)
	out2 := make([]int32, w2*h)
	for y := range h {
		src := in.data[y*w : (y+1)*w]
		r1 := out1[y*w1 : (y+1)*w1]
		r2 := out2[y*w2 : (y+1)*w2]
		for x := range w2 {
			first := int64(src[2*x])
			second := int64(src[2*x+1])
			diff := first - second
			r1[x] = int32(first - diff/2)
		}
		if w1 > w2 {
			r1[w2] = src[2*w2]
		}
		for x := range w2 {
			first := int64(src[2*x])
			second := int64(src[2*x+1])
			avg := int64(r1[x])
			nextAvg := avg
			if x+1 < w1 {
				nextAvg = int64(r1[x+1])
			}
			left := avg
			if x > 0 {
				left = int64(src[2*x-1])
			}
			r2[x] = int32((first - second) - squeezeTendency(left, avg, nextAvg))
		}
	}
	hs := in.hshift
	if hs >= 0 {
		hs++
	}
	return modularChannel{w: w1, h: h, hshift: hs, vshift: in.vshift, quantStep: in.quantStep, data: out1},
		modularChannel{w: w2, h: h, hshift: hs, vshift: in.vshift, quantStep: in.quantStep, data: out2}
}

// vertFSqueeze 对单通道执行垂直方向Squeeze正向小波分解
// 入参: in 输入Modular通道
// 返回: modularChannel 垂直低频均值通道, modularChannel 垂直高频残差通道
func vertFSqueeze(in modularChannel) (modularChannel, modularChannel) {
	w, h := in.w, in.h
	h1 := (h + 1) / 2
	h2 := h / 2
	out1 := make([]int32, w*h1)
	out2 := make([]int32, w*h2)
	for y := range h2 {
		s0 := in.data[(2*y)*w : (2*y+1)*w]
		s1 := in.data[(2*y+1)*w : (2*y+2)*w]
		r1 := out1[y*w : (y+1)*w]
		for x := range w {
			first := int64(s0[x])
			second := int64(s1[x])
			diff := first - second
			r1[x] = int32(first - diff/2)
		}
	}
	if h1 > h2 {
		copy(out1[h2*w:(h2+1)*w], in.data[(2*h2)*w:(2*h2+1)*w])
	}
	for y := range h2 {
		s0 := in.data[(2*y)*w : (2*y+1)*w]
		s1 := in.data[(2*y+1)*w : (2*y+2)*w]
		r1 := out1[y*w : (y+1)*w]
		r2 := out2[y*w : (y+1)*w]
		var r1Next, topRow []int32
		if y+1 < h1 {
			r1Next = out1[(y+1)*w : (y+2)*w]
		}
		if y > 0 {
			topRow = in.data[(2*y-1)*w : (2*y)*w]
		}
		for x := range w {
			first := int64(s0[x])
			second := int64(s1[x])
			avg := int64(r1[x])
			nextAvg := avg
			if r1Next != nil {
				nextAvg = int64(r1Next[x])
			}
			top := avg
			if topRow != nil {
				top = int64(topRow[x])
			}
			r2[x] = int32((first - second) - squeezeTendency(top, avg, nextAvg))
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

// buildChannelDataDrivenSubtree 基于单通道局部采样统计通过33桶熵增益贪心构建通道级决策子树，支持配置最大深度、分裂增益与跨通道参考属性
// 入参: ch 待建模通道, prevCh 可选前一参考同尺寸通道（非nil且mul==1时评估Property16/18跨通道属性）, defaultPred 默认预测器编号, mul 通道量化步长, allowWP 是否允许评估加权预测器, wp 加权预测器参数, maxDepth 最大分裂深度, minGain 最小分裂熵增益阈值
// 返回: *maTreeBuildNode 该通道的最优决策子树根节点
func buildChannelDataDrivenSubtree(ch, prevCh *modularChannel, defaultPred uint8, mul int32, allowWP bool, wp wpParams, maxDepth int, minGain float64) *maTreeBuildNode {
	if ch.w <= 0 || ch.h <= 0 || ch.w*ch.h < 128 {
		return &maTreeBuildNode{prop: -1, pred: defaultPred, mul: mul}
	}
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
	candProps := []int32{4, 5, 10, 11, 12}
	if allowWP && defaultPred != 0 {
		candProps = append(candProps, 15)
	}
	usePrev := prevCh != nil && mul <= 1 && prevCh.w == ch.w && prevCh.h == ch.h && prevCh.hshift == ch.hshift && prevCh.vshift == ch.vshift && len(prevCh.data) >= ch.w*ch.h
	if usePrev {
		candProps = append(candProps, 16, 18)
	}
	w, h := ch.w, ch.h
	subW, subH := min(w, 256), min(h, 256)
	ox := (w - subW) / 2
	oy := (h - subH) / 2
	step := 1
	if subW*subH > 8192 {
		step = 2
	}
	type samplePt struct {
		props [8]int32
		bits  [5]uint8
	}
	samples := make([]samplePt, 0, min(subW*subH, 8192))
	var wst *wpState
	if allowWP && defaultPred != 0 {
		wst = newWPState(wp, subW)
	}
	subData := make([]int32, subW*subH)
	for y := range subH {
		copy(subData[y*subW:(y+1)*subW], ch.data[(oy+y)*w+ox:(oy+y)*w+ox+subW])
	}
	var prevSub []int32
	if usePrev {
		prevSub = make([]int32, subW*subH)
		for y := range subH {
			copy(prevSub[y*subW:(y+1)*subW], prevCh.data[(oy+y)*w+ox:(oy+y)*w+ox+subW])
		}
	}
	mul64 := int64(mul)
	for y := range subH {
		if wst != nil && y > 0 {
			wst.nextRow()
		}
		rowOff := y * subW
		for x := range subW {
			wv, nv, nwv, nev, nnv, neev, wwv := modNeighbors(subData, subW, x, y)
			var wpPred int64
			var maxErr int32
			if wst != nil {
				wpPred, maxErr = wst.predict(x, y, wv, nv, nwv, nev, nnv)
				wst.update(x, int64(subData[rowOff+x]))
			}
			if (x%step) != 0 || (y%step) != 0 {
				continue
			}
			var sp samplePt
			sp.props[0] = absInt32Safe(nv)
			sp.props[1] = absInt32Safe(wv)
			sp.props[2] = int32(wv - nwv)
			sp.props[3] = int32(nwv - nv)
			sp.props[4] = int32(nv - nev)
			nextP := 5
			if allowWP && defaultPred != 0 {
				sp.props[nextP] = maxErr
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
				sp.props[nextP] = absInt32Safe(rC)
				sp.props[nextP+1] = absInt32Safe(rC - rG)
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
				sp.bits[pi] = uint8(bits.Len32(u))
			}
			samples = append(samples, sp)
		}
	}
	if len(samples) < 128 {
		return &maTreeBuildNode{prop: -1, pred: defaultPred, mul: mul}
	}
	scaleRatio := float64(w*h) / float64(len(samples))
	evalNode := func(idxs []int) (uint8, float64) {
		bestPred := candPreds[0]
		bestBits := math.MaxFloat64
		n := float64(len(idxs))
		logN := math.Log2(n)
		for pi, pr := range candPreds {
			var hist [33]int
			var extra float64
			for _, si := range idxs {
				b := samples[si].bits[pi]
				hist[b]++
				if b > 1 {
					extra += float64(b - 1)
				}
			}
			ent := n * logN
			for _, c := range hist {
				if c > 0 {
					fc := float64(c)
					ent -= fc * math.Log2(fc)
				}
			}
			tot := ent + extra
			if tot < bestBits {
				bestBits = tot
				bestPred = pr
			}
		}
		return bestPred, bestBits
	}
	allIdxs := make([]int, len(samples))
	for i := range samples {
		allIdxs[i] = i
	}
	var splitRec func(idxs []int, depth int, mins, maxs [8]int32) *maTreeBuildNode
	splitRec = func(idxs []int, depth int, mins, maxs [8]int32) *maTreeBuildNode {
		bestPred, baseBits := evalNode(idxs)
		if depth >= maxDepth || len(idxs) < 128 {
			return &maTreeBuildNode{prop: -1, pred: bestPred, mul: mul}
		}
		bestPropIdx := -1
		bestThresh := int32(0)
		bestGain := 0.0
		var bestLeft, bestRight []int
		vals := make([]int32, len(idxs))
		leftBuf := make([]int, 0, len(idxs))
		rightBuf := make([]int, 0, len(idxs))
		for pIdx := range len(candProps) {
			for i, si := range idxs {
				vals[i] = samples[si].props[pIdx]
			}
			sort.Slice(vals, func(i, j int) bool { return vals[i] < vals[j] })
			t0 := vals[len(vals)/4]
			t1 := vals[len(vals)/2]
			t2 := vals[(len(vals)*3)/4]
			threshs := [3]int32{t0, t1, t2}
			for ti, th := range threshs {
				if ti > 0 && th == threshs[ti-1] {
					continue
				}
				if th < mins[pIdx] || th >= maxs[pIdx] {
					continue
				}
				leftBuf = leftBuf[:0]
				rightBuf = rightBuf[:0]
				for _, si := range idxs {
					if samples[si].props[pIdx] > th {
						leftBuf = append(leftBuf, si)
					} else {
						rightBuf = append(rightBuf, si)
					}
				}
				if len(leftBuf) < 64 || len(rightBuf) < 64 {
					continue
				}
				_, lBits := evalNode(leftBuf)
				_, rBits := evalNode(rightBuf)
				gain := (baseBits - (lBits + rBits)) * scaleRatio
				if gain > bestGain {
					bestGain = gain
					bestPropIdx = pIdx
					bestThresh = th
					bestLeft = append(bestLeft[:0], leftBuf...)
					bestRight = append(bestRight[:0], rightBuf...)
				}
			}
		}
		if bestPropIdx < 0 || bestGain < minGain {
			return &maTreeBuildNode{prop: -1, pred: bestPred, mul: mul}
		}
		lMins, rMaxs := mins, maxs
		lMins[bestPropIdx] = bestThresh + 1
		rMaxs[bestPropIdx] = bestThresh
		return &maTreeBuildNode{
			prop:  candProps[bestPropIdx],
			val:   bestThresh,
			left:  splitRec(bestLeft, depth+1, lMins, maxs),
			right: splitRec(bestRight, depth+1, mins, rMaxs),
		}
	}
	var initMins, initMaxs [8]int32
	for i := range 8 {
		initMins[i] = math.MinInt32
		initMaxs[i] = math.MaxInt32
	}
	return splitRec(allIdxs, 0, initMins, initMaxs)
}

// buildChannelSubtreeMerged 按通道索引将多个Modular通道的数据驱动子树归并为单棵二叉树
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
	for c := range numCh {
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
		} else {
			subtrees[c] = &maTreeBuildNode{prop: -1, pred: pr, mul: qs}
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

// collectModularTokens 使用给定MA决策树对前numCh个通道执行逐像素预测与量化并收集有序熵令牌，支持Property16及以上跨通道属性
// 入参: mi 待编码的Modular图像, numCh 需编码的通道数, nodes 层序MA决策树节点列表, streamIdx 当前子流索引
// 返回: []entropyToken 收集得到的熵令牌切片, uint32 参与编码通道的最大宽度
func collectModularTokens(mi *modularImage, numCh int, nodes []maNode, streamIdx int) ([]entropyToken, uint32) {
	usesWP := false
	maxProp := int32(15)
	for _, nd := range nodes {
		if nd.property == 15 || (nd.property < 0 && nd.predictor == 6) {
			usesWP = true
		}
		if nd.property > maxProp {
			maxProp = nd.property
		}
	}
	needPrev := maxProp >= 16
	var recChans [][]int32
	if needPrev {
		recChans = make([][]int32, numCh)
	}
	totalPix := 0
	maxW := uint32(0)
	for i := range numCh {
		ch := &mi.channels[i]
		if ch.w == 0 || ch.h == 0 {
			continue
		}
		totalPix += ch.w * ch.h
		if uint32(ch.w) > maxW {
			maxW = uint32(ch.w)
		}
	}
	tokens := make([]entropyToken, 0, totalPix)
	for chIdx := range numCh {
		ch := &mi.channels[chIdx]
		w, h := ch.w, ch.h
		if w == 0 || h == 0 {
			continue
		}
		var prevRefs []int
		if needPrev {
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
		propLen := max(16+len(prevRefs)*4, int(maxProp)+1)
		props := make([]int32, propLen)
		props[0] = int32(chIdx)
		props[1] = int32(streamIdx)
		var wst *wpState
		if usesWP {
			wst = newWPState(mi.wp, w)
		}
		rec := make([]int32, w*h)
		src := ch.data
		if len(nodes) == 1 && nodes[0].property < 0 {
			ln := &nodes[0]
			pred := ln.predictor
			off := int64(ln.offset)
			mul := int64(ln.multiplier)
			lCtx := uint16(ln.ctx)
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
					if mul <= 1 {
						qDiff32 = int32(rawDiff)
						recVal = int32(predVal + int64(qDiff32) + off)
					} else {
						var qDiff int64
						if rawDiff >= 0 {
							qDiff = (rawDiff + mul/2) / mul
						} else {
							qDiff = -((-rawDiff + mul/2) / mul)
						}
						qDiff32 = int32(clamp64(qDiff, math.MinInt32, math.MaxInt32))
						recVal = int32(predVal + int64(qDiff32)*mul + off)
					}
					rec[rowOff+x] = recVal
					if wst != nil {
						wst.update(x, int64(recVal))
					}
					tokens = append(tokens, entropyToken{ctx: lCtx, val: packSigned(qDiff32)})
				}
			}
			if needPrev {
				recChans[chIdx] = rec
			}
			continue
		}
		for y := range h {
			if wst != nil && y > 0 {
				wst.nextRow()
			}
			props[2] = int32(y)
			rowOff := y * w
			interiorY := y >= 2
			var prevProp9 int64
			for x := range w {
				props[3] = int32(x)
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
				var maxErr int32
				if wst != nil {
					wpPred, maxErr = wst.predict(x, y, wv, nv, nwv, nev, nnv)
				}
				curProp9 := wv + nv - nwv
				props[4] = absInt32Safe(nv)
				props[5] = absInt32Safe(wv)
				props[6] = int32(nv)
				props[7] = int32(wv)
				if x > 0 {
					props[8] = int32(wv - prevProp9)
				} else {
					props[8] = int32(wv)
				}
				props[9] = int32(curProp9)
				props[10] = int32(wv - nwv)
				props[11] = int32(nwv - nv)
				props[12] = int32(nv - nev)
				props[13] = int32(nv - nnv)
				props[14] = int32(wv - wwv)
				props[15] = maxErr
				prevProp9 = curProp9
				if len(prevRefs) > 0 {
					k := 16
					for _, j := range prevRefs {
						pd := recChans[j]
						rC := int64(pd[rowOff+x])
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
						props[k] = absInt32Safe(rC)
						props[k+1] = int32(rC)
						props[k+2] = absInt32Safe(rC - rG)
						props[k+3] = int32(rC - rG)
						k += 4
					}
				}
				idx := uint32(0)
				for nodes[idx].property >= 0 {
					nd := &nodes[idx]
					var pv int32
					if int(nd.property) < len(props) {
						pv = props[nd.property]
					}
					if pv > nd.value {
						idx = nd.left
					} else {
						idx = nd.right
					}
				}
				ln := &nodes[idx]
				predVal := modPredict(ln.predictor, wv, nv, nwv, nev, nnv, neev, wwv, wpPred)
				rawDiff := int64(src[rowOff+x]) - predVal - int64(ln.offset)
				mul := int64(ln.multiplier)
				var qDiff32 int32
				var recVal int32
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
				if wst != nil {
					wst.update(x, int64(recVal))
				}
				tokens = append(tokens, entropyToken{ctx: uint16(ln.ctx), val: packSigned(qDiff32)})
			}
		}
		if needPrev {
			recChans[chIdx] = rec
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
	tokens, maxW := collectModularTokens(mi, numCh, nodes, 0)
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
