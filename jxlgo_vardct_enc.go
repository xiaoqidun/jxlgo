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
	"math/bits"
	"sort"
	"sync"
	"unicode/utf8"
)

// defaultInvGabKernels 静态预计算默认Gaborish权重对应的三通道5x5频域精确逆核
var defaultInvGabKernels = buildInvGabKernels(defaultRestorationFilter().GabWeights)

// vardctEncSBWorkPool 复用VarDCT编码端64x64超块融合流水线工作区以消除worker级堆分配
var vardctEncSBWorkPool sync.Pool

// vardctEncSBWork 保存单个VarDCT编码worker在64x64超块原地融合流水线中复用的单精度浮点与整数工作切片
type vardctEncSBWork struct {
	samp    []float32
	rawY    []float32
	scratch []float32
	lf      []float32
	qY      []int32
	qX      []int32
	qB      []int32
	resX    []float32
	resB    []float32
	sbRawX  []float32
	sbRawB  []float32
	sbRecY  []float32
}

// invGabKernel 保存单通道5x5对称逆Gaborish锐化滤波核的6个归一化权重与有效标志
type invGabKernel struct {
	valid bool
	k00   float32
	k01   float32
	k11   float32
	k02   float32
	k12   float32
	k22   float32
}

// rawDequant8x8 保存自定义8x8原始整数反量化矩阵及其浮点缩放分母
type rawDequant8x8 struct {
	denom float32
	mats  [3][64]int32
}

// customDequantEntry 描述17种VarDCT反量化矩阵之一在Mode0至7中的编码参数
type customDequantEntry struct {
	mode        uint8
	hornuss     [3][3]float64
	dct2        [3][6]float64
	dct4Scale   [3][2]float64
	dct4x8Scale [3]float64
	afv         [3][9]float64
	dp          [3][]float64
	dp48        [3][]float64
	dp44        [3][]float64
	rawDenom    float32
	rawMats     [3][]int32
}

// frameFeaturesEncode 汇总编码帧需写入全局段的补丁、样条曲线与噪声合成特征
type frameFeaturesEncode struct {
	patches []patchEntry
	splines []Spline
	noise   *noiseParams
}

// getVarDCTEncSBWork 从对象池获取VarDCT超块编码工作区，未命中时按默认64x64跨界容量初始化
// 返回: *vardctEncSBWork 可用的超块编码工作区指针
func getVarDCTEncSBWork() *vardctEncSBWork {
	if w, ok := vardctEncSBWorkPool.Get().(*vardctEncSBWork); ok {
		return w
	}
	return &vardctEncSBWork{
		samp:    make([]float32, 1024),
		rawY:    make([]float32, 1024),
		scratch: make([]float32, 4096),
		lf:      make([]float32, 64),
		qY:      make([]int32, 1024),
		qX:      make([]int32, 1024),
		qB:      make([]int32, 1024),
		resX:    make([]float32, 1024),
		resB:    make([]float32, 1024),
		sbRawX:  make([]float32, 8192),
		sbRawB:  make([]float32, 8192),
		sbRecY:  make([]float32, 8192),
	}
}

// putVarDCTEncSBWork 将未超容量上限的VarDCT超块编码工作区归还对象池复用
// 入参: w 待归还的超块编码工作区指针
func putVarDCTEncSBWork(w *vardctEncSBWork) {
	if w == nil {
		return
	}
	if cap(w.sbRawX) <= 65536 && cap(w.scratch) <= 65536 && cap(w.samp) <= 16384 {
		vardctEncSBWorkPool.Put(w)
	}
}

// writeRestorationFilter 将Gaborish与EPF恢复滤波配置写入帧头位流
// 入参: bw 位流写入器, rf 恢复滤波器配置, encoding 当前帧编码模式
// 返回: error 位流写入错误
func writeRestorationFilter(bw *bitWriter, rf RestorationFilter, encoding Encoding) error {
	if rf.Gaborish && rf.GabCustom {
		for c := range 3 {
			if err := validateF16(rf.GabWeights[c][0]); err != nil {
				return formatErr("frame", "degenerate gaborish weights")
			}
			if err := validateF16(rf.GabWeights[c][1]); err != nil {
				return formatErr("frame", "degenerate gaborish weights")
			}
			q1 := float64(f16ToF32(f32ToF16(rf.GabWeights[c][0])))
			q2 := float64(f16ToF32(f32ToF16(rf.GabWeights[c][1])))
			if math.Abs(1.0+4.0*q1+4.0*q2) < 1e-8 {
				return formatErr("frame", "degenerate gaborish weights")
			}
		}
	}
	if rf.EPFIters > 3 {
		return formatErr("frame", "invalid EPF iterations")
	}
	if rf.EPFIters > 0 {
		if encoding == EncodingVarDCT && rf.EPFSharpCustom {
			for i := range 8 {
				if err := validateF16(rf.EPFSharpLUT[i]); err != nil {
					return formatErr("frame", "invalid EPF sharp LUT value")
				}
			}
		}
		if rf.EPFWeightCustom {
			for i := range 3 {
				if err := validateF16(rf.EPFChannelScale[i]); err != nil {
					return formatErr("frame", "invalid EPF channel scale")
				}
			}
		}
		if rf.EPFSigmaCustom {
			if encoding == EncodingVarDCT {
				if err := validateF16(rf.EPFQuantMul); err != nil {
					return formatErr("frame", "invalid EPF sigma parameter")
				}
			}
			for _, f := range []float32{rf.EPFPass0Scale, rf.EPFPass2Scale, rf.EPFBorderSADMul} {
				if err := validateF16(f); err != nil {
					return formatErr("frame", "invalid EPF sigma parameter")
				}
			}
		}
		if encoding == EncodingModular {
			if err := validateF16(rf.EPFSigmaModular); err != nil {
				return formatErr("frame", "invalid EPF modular sigma")
			}
			qSig := float64(f16ToF32(f32ToF16(rf.EPFSigmaModular)))
			if qSig < 1e-8 {
				return formatErr("frame", "invalid EPF modular sigma")
			}
		}
	}
	def := defaultRestorationFilter()
	isDefault := rf.Gaborish == def.Gaborish && !rf.GabCustom &&
		rf.EPFIters == def.EPFIters && !rf.EPFSharpCustom && !rf.EPFWeightCustom && !rf.EPFSigmaCustom &&
		(encoding == EncodingVarDCT || rf.EPFSigmaModular == def.EPFSigmaModular)
	bw.writeBool(isDefault)
	if isDefault {
		return nil
	}
	bw.writeBool(rf.Gaborish)
	if rf.Gaborish {
		bw.writeBool(rf.GabCustom)
		if rf.GabCustom {
			for c := range 3 {
				bw.writeF16(rf.GabWeights[c][0])
				bw.writeF16(rf.GabWeights[c][1])
			}
		}
	}
	bw.writeBits(uint64(rf.EPFIters), 2)
	if rf.EPFIters > 0 {
		if encoding == EncodingVarDCT {
			bw.writeBool(rf.EPFSharpCustom)
			if rf.EPFSharpCustom {
				for i := range 8 {
					bw.writeF16(rf.EPFSharpLUT[i])
				}
			}
		}
		bw.writeBool(rf.EPFWeightCustom)
		if rf.EPFWeightCustom {
			for i := range 3 {
				bw.writeF16(rf.EPFChannelScale[i])
			}
			bw.writeF16(0.45)
			bw.writeF16(0.6)
		}
		bw.writeBool(rf.EPFSigmaCustom)
		if rf.EPFSigmaCustom {
			if encoding == EncodingVarDCT {
				bw.writeF16(rf.EPFQuantMul)
			}
			bw.writeF16(rf.EPFPass0Scale)
			bw.writeF16(rf.EPFPass2Scale)
			bw.writeF16(rf.EPFBorderSADMul)
		}
		if encoding == EncodingModular {
			bw.writeF16(rf.EPFSigmaModular)
		}
	}
	bw.writeU64(0)
	return nil
}

// writePassesInfo 将帧的多Pass渐进移位与降采样配置写入帧头位流
// 入参: bw 位流写入器, p 多Pass配置结构
// 返回: error 位流写入错误
func writePassesInfo(bw *bitWriter, p PassesInfo) error {
	np := p.NumPasses
	if np == 0 {
		np = 1
	}
	if err := bw.writeU32(np, 1, 0, 2, 0, 3, 0, 4, 3); err != nil {
		return err
	}
	if np == 1 {
		return nil
	}
	if p.NumDS > np {
		return formatErr("frame", "num_ds > num_passes")
	}
	if len(p.Downsample) < int(p.NumDS) || len(p.LastPass) < int(p.NumDS) {
		return formatErr("frame", "passes info slice shorter than num_ds")
	}
	if err := bw.writeU32(p.NumDS, 0, 0, 1, 0, 2, 0, 3, 1); err != nil {
		return err
	}
	for i := range np - 1 {
		var s uint8
		if int(i) < len(p.Shift) {
			s = p.Shift[i]
			if s > 3 {
				return formatErr("frame", "pass shift out of range")
			}
		}
		bw.writeBits(uint64(s), 2)
	}
	for i := range p.NumDS {
		if i > 0 && p.Downsample[i] >= p.Downsample[i-1] {
			return formatErr("frame", "non-decreasing pass downsample")
		}
		if err := bw.writeU32(p.Downsample[i], 1, 0, 2, 0, 4, 0, 8, 0); err != nil {
			return err
		}
	}
	for i := range p.NumDS {
		if p.LastPass[i] >= np {
			return formatErr("frame", "last_pass >= num_passes")
		}
		if i > 0 && p.LastPass[i] <= p.LastPass[i-1] {
			return formatErr("frame", "non-increasing last_pass")
		}
		if err := bw.writeU32(p.LastPass[i], 0, 0, 1, 0, 2, 0, 0, 3); err != nil {
			return err
		}
	}
	return nil
}

// writeFrameHeader 按JXL标准顺序将完整帧头结构编码写入位流
// 入参: bw 位流写入器, fh 待编码的帧头, hdr 所属码流头
// 返回: error 位流写入错误
func writeFrameHeader(bw *bitWriter, fh *frameHeader, hdr *codestreamHeader) error {
	if fh.frameType == FrameLF {
		if fh.lfLevel < 1 || fh.lfLevel > 4 {
			return formatErr("frame", "LF frame level out of range")
		}
		if fh.lfLevel == 4 && (fh.flags&FlagUseLFFrame) != 0 {
			return formatErr("frame", "LF level 4 frame cannot use LF frame")
		}
		if fh.flags&(FlagNoise|FlagPatches|FlagSplines) != 0 {
			return formatErr("frame", "LF frame forbids noise, patches and splines")
		}
		if fh.upsampling > 1 {
			return formatErr("frame", "LF frame must use upsampling 1")
		}
		for _, eu := range fh.ecUpsampling {
			if eu > 1 {
				return formatErr("frame", "LF frame extra channel must use upsampling 1")
			}
		}
	}
	if !utf8.ValidString(fh.name) {
		return formatErr("frame", "frame name is not valid UTF-8")
	}
	if hdr.xybEncoded && fh.encoding == EncodingVarDCT && (fh.xQMScale > 7 || fh.bQMScale > 7) {
		return formatErr("frame", "QM scale out of range")
	}
	bw.zeroPadToByte()
	defXQM := uint8(2)
	if hdr.xybEncoded {
		defXQM = 3
	}
	allDef := fh.frameType == FrameRegular &&
		fh.encoding == EncodingVarDCT &&
		fh.flags == 0 &&
		!fh.doYCbCr &&
		fh.jpegUpsampling == ([3]uint8{}) &&
		(fh.upsampling == 0 || fh.upsampling == 1) &&
		fh.xQMScale == defXQM &&
		fh.bQMScale == 2 &&
		fh.passes.NumPasses <= 1 &&
		!fh.haveCrop &&
		fh.x0 == 0 && fh.y0 == 0 &&
		fh.width == hdr.width && fh.height == hdr.height &&
		fh.blendingInfo == (BlendingInfo{Mode: BlendReplace}) &&
		!hdr.haveAnimation &&
		fh.duration == 0 && fh.timecode == 0 &&
		fh.isLast &&
		fh.name == "" &&
		fh.restoration == defaultRestorationFilter()
	if allDef {
		for _, eu := range fh.ecUpsampling {
			if eu != 0 && eu != 1 {
				allDef = false
				break
			}
		}
	}
	if allDef {
		for _, eb := range fh.ecBlendingInfo {
			if eb != (BlendingInfo{Mode: BlendReplace}) {
				allDef = false
				break
			}
		}
	}
	if allDef {
		bw.writeBool(true)
		return nil
	}
	const validFrameFlags = FlagNoise | FlagPatches | FlagSplines | FlagUseLFFrame | FlagSkipAdaptiveLFSmoothing
	if fh.frameType > FrameSkipProgressive {
		return formatErr("frame", "invalid frame type")
	}
	if fh.encoding > EncodingModular {
		return formatErr("frame", "invalid frame encoding")
	}
	if fh.flags&^validFrameFlags != 0 {
		return formatErr("frame", "unknown frame flags")
	}
	if fh.groupSizeShift > 3 {
		return formatErr("frame", "invalid group size shift")
	}
	if fh.saveAsReference > 3 {
		return formatErr("frame", "invalid reference frame slot")
	}
	bw.writeBool(false)
	bw.writeBits(uint64(fh.frameType), 2)
	bw.writeBits(uint64(fh.encoding), 1)
	bw.writeU64(uint64(fh.flags))
	if !hdr.xybEncoded {
		bw.writeBool(fh.doYCbCr)
	}
	if !hdr.xybEncoded && fh.doYCbCr && (fh.flags&FlagUseLFFrame) == 0 {
		for i := range 3 {
			if fh.jpegUpsampling[i] > 3 {
				return formatErr("frame", "invalid JPEG upsampling factor")
			}
			bw.writeBits(uint64(fh.jpegUpsampling[i]), 2)
		}
	}
	if (fh.flags & FlagUseLFFrame) == 0 {
		up := fh.upsampling
		if up == 0 {
			up = 1
		}
		if err := bw.writeU32(up, 1, 0, 2, 0, 4, 0, 8, 0); err != nil {
			return err
		}
		for i := range hdr.extraChannels {
			eu := uint32(1)
			if i < len(fh.ecUpsampling) && fh.ecUpsampling[i] > 0 {
				eu = fh.ecUpsampling[i]
			}
			totalECUp := uint64(eu) << hdr.extraChannels[i].DimShift
			if totalECUp < uint64(up) {
				return formatErr("frame", "extra channel effective upsampling less than colour upsampling")
			}
			if totalECUp > 8 {
				return formatErr("frame", "extra channel effective upsampling exceeds 8")
			}
			if err := bw.writeU32(eu, 1, 0, 2, 0, 4, 0, 8, 0); err != nil {
				return err
			}
		}
	}
	if fh.encoding == EncodingModular {
		bw.writeBits(uint64(fh.groupSizeShift), 2)
	}
	if hdr.xybEncoded && fh.encoding == EncodingVarDCT {
		bw.writeBits(uint64(fh.xQMScale), 3)
		bw.writeBits(uint64(fh.bQMScale), 3)
	}
	if fh.frameType != FrameReferenceOnly {
		if err := writePassesInfo(bw, fh.passes); err != nil {
			return err
		}
	}
	if fh.frameType == FrameLF {
		bw.writeBits(uint64(fh.lfLevel-1), 2)
	}
	haveCrop := fh.frameType != FrameLF && fh.haveCrop
	if haveCrop && (fh.flags&FlagUseLFFrame) != 0 && (fh.x0 != 0 || fh.y0 != 0 || fh.width != hdr.width || fh.height != hdr.height) {
		return formatErr("frame", "use_lf_frame forbids custom crop")
	}
	if fh.frameType != FrameLF {
		bw.writeBool(haveCrop)
	}
	if haveCrop {
		if fh.width == 0 || fh.height == 0 {
			return formatErr("frame", "zero cropped frame dimension")
		}
		maxIntU := uint64(int(^uint(0) >> 1))
		if uint64(fh.width) > maxIntU || uint64(fh.height) > maxIntU || uint64(fh.width) > maxIntU/uint64(fh.height) {
			return formatErr("frame", "cropped frame dimensions overflow")
		}
		if fh.frameType != FrameReferenceOnly {
			if err := bw.writeU32(packSigned(fh.x0), 0, 8, 256, 11, 2304, 14, 18688, 30); err != nil {
				return err
			}
			if err := bw.writeU32(packSigned(fh.y0), 0, 8, 256, 11, 2304, 14, 18688, 30); err != nil {
				return err
			}
		}
		if err := bw.writeU32(fh.width, 0, 8, 256, 11, 2304, 14, 18688, 30); err != nil {
			return err
		}
		if err := bw.writeU32(fh.height, 0, 8, 256, 11, 2304, 14, 18688, 30); err != nil {
			return err
		}
	}
	normalFrame := fh.frameType == FrameRegular || fh.frameType == FrameSkipProgressive
	fullFrame := !haveCrop || (fh.x0 <= 0 && fh.y0 <= 0 && int64(fh.x0)+int64(fh.width) >= int64(hdr.width) && int64(fh.y0)+int64(fh.height) >= int64(hdr.height))
	resetsCanvas := normalFrame && fullFrame && fh.blendingInfo.Mode == BlendReplace
	numExtra := len(hdr.extraChannels)
	isLast := fh.isLast
	if fh.frameType == FrameReferenceOnly || fh.frameType == FrameLF {
		isLast = false
	}
	if normalFrame {
		if err := writeBlendingInfo(bw, fh.blendingInfo, numExtra, fullFrame); err != nil {
			return err
		}
		for i := range numExtra {
			ebi := fh.blendingInfo
			if i < len(fh.ecBlendingInfo) {
				ebi = fh.ecBlendingInfo[i]
			}
			if err := writeBlendingInfo(bw, ebi, numExtra, fullFrame); err != nil {
				return err
			}
		}
		if hdr.haveAnimation {
			if err := bw.writeU32(fh.duration, 0, 0, 1, 0, 0, 8, 0, 32); err != nil {
				return err
			}
			if hdr.animation.HaveTimecodes {
				bw.writeBits(uint64(fh.timecode), 32)
			}
		}
		bw.writeBool(isLast)
	}
	if fh.frameType != FrameLF && !isLast {
		bw.writeBits(uint64(fh.saveAsReference), 2)
	}
	canRef := !isLast && (fh.duration == 0 || fh.saveAsReference != 0) && fh.frameType != FrameLF
	if fh.frameType == FrameReferenceOnly || (resetsCanvas && canRef) {
		if fh.frameType == FrameReferenceOnly && !fh.saveBeforeCT && haveCrop && (fh.x0 != 0 || fh.y0 != 0 || fh.width < hdr.width || fh.height < hdr.height) {
			return formatErr("frame", "post-color-transform reference frame forbids invalid crop")
		}
		bw.writeBool(fh.saveBeforeCT)
	}
	if err := bw.writeU32(uint32(len(fh.name)), 0, 0, 0, 4, 16, 5, 48, 10); err != nil {
		return err
	}
	for i := range len(fh.name) {
		bw.writeBits(uint64(fh.name[i]), 8)
	}
	if err := writeRestorationFilter(bw, fh.restoration, fh.encoding); err != nil {
		return err
	}
	bw.writeU64(0)
	return nil
}

// writeLFChannelDequant 将VarDCT三通道低频反量化乘数写入位流
// 入参: bw 位流写入器, lfDequant 三通道低频反量化乘数, allDefault 是否采用标准默认值
// 返回: error 半精度参数非法或越界时返回错误
func writeLFChannelDequant(bw *bitWriter, lfDequant [3]float32, allDefault bool) error {
	bw.writeBool(allDefault)
	if allDefault {
		return nil
	}
	for c := range 3 {
		v := lfDequant[c] * 128.0
		if err := validateF16(v); err != nil {
			return formatErr("vardct", "invalid LF channel dequant")
		}
		if float64(f16ToF32(f32ToF16(v))) < 1e-8 {
			return formatErr("vardct", "invalid LF channel dequant")
		}
		bw.writeF16(v)
	}
	return nil
}

// writeQuantizer 将VarDCT帧全局量化缩放因子与低频量化因子写入位流
// 入参: bw 位流写入器, q 帧量化器参数
// 返回: error 位流写入错误
func writeQuantizer(bw *bitWriter, q vardctQuantizer) error {
	if err := bw.writeU32(q.globalScale, 1, 11, 2049, 11, 4097, 12, 8193, 16); err != nil {
		return err
	}
	return bw.writeU32(q.quantLF, 16, 0, 1, 5, 1, 8, 1, 16)
}

// writeLFChannelCorr 将VarDCT通道间色彩相关性参数写入位流
// 入参: bw 位流写入器, corr 通道相关性参数, allDefault 是否采用标准默认值
// 返回: error 位流写入错误
func writeLFChannelCorr(bw *bitWriter, corr lfChannelCorr, allDefault bool) error {
	bw.writeBool(allDefault)
	if allDefault {
		return nil
	}
	if err := bw.writeU32(corr.colourFactor, 84, 0, 256, 0, 2, 8, 258, 16); err != nil {
		return err
	}
	if err := validateF16(corr.baseCorrX); err != nil || math.Abs(float64(f16ToF32(f32ToF16(corr.baseCorrX)))) > 4.0 {
		return formatErr("vardct", "base_correlation_x out of range")
	}
	if err := validateF16(corr.baseCorrB); err != nil || math.Abs(float64(f16ToF32(f32ToF16(corr.baseCorrB)))) > 4.0 {
		return formatErr("vardct", "base_correlation_b out of range")
	}
	bw.writeF16(corr.baseCorrX)
	bw.writeF16(corr.baseCorrB)
	bw.writeBits(uint64(corr.xFactorLF), 8)
	bw.writeBits(uint64(corr.bFactorLF), 8)
	return nil
}

// writeDctParams 将三通道自定义DCT径向量化频带参数写入位流
// 入参: bw 位流写入器, dp 三通道径向参数切片（各通道首项为已乘64倍的基准权重）
// 返回: error 参数越界或位流写入错误
func writeDctParams(bw *bitWriter, dp [3][]float64) error {
	np := len(dp[0])
	if np < 1 || np > 16 || len(dp[1]) != np || len(dp[2]) != np {
		return formatErr("vardct", "invalid dct dequant parameter count")
	}
	bw.writeBits(uint64(np-1), 4)
	for c := range 3 {
		base := float32(dp[c][0] / 64.0)
		if err := validateF16(base); err != nil || f16ToF32(f32ToF16(base)) < 1e-8 {
			return formatErr("vardct", "invalid dct dequant base parameter")
		}
		bw.writeF16(base)
		for i := 1; i < np; i++ {
			v := float32(dp[c][i])
			if err := validateF16(v); err != nil {
				return formatErr("vardct", "invalid dct dequant parameter")
			}
			bw.writeF16(v)
		}
	}
	return nil
}

// writeDequantMatricesSpec 按Mode0至7完整编码17种VarDCT反量化矩阵定义并写入位流
// 入参: bw 位流写入器, entries 可选17项自定义矩阵配置（nil或全Mode0时写入全默认标志）
// 返回: error 参数非法或Modular编码错误
func writeDequantMatricesSpec(bw *bitWriter, entries *[17]customDequantEntry) error {
	if entries == nil {
		bw.writeBool(true)
		return nil
	}
	allDef := true
	for idx := range 17 {
		if entries[idx].mode != 0 {
			allDef = false
			break
		}
	}
	if allDef {
		bw.writeBool(true)
		return nil
	}
	bw.writeBool(false)
	for idx := range 17 {
		e := &entries[idx]
		if e.mode > 7 {
			return formatErr("vardct", "invalid dequant matrix mode")
		}
		rows, cols := quantMatrixDims[idx][0], quantMatrixDims[idx][1]
		bw.writeBits(uint64(e.mode), 3)
		switch e.mode {
		case 0:
		case 1:
			if rows != 8 || cols != 8 {
				return formatErr("vardct", "mode 1 dequant requires 8x8 matrix")
			}
			for c := range 3 {
				for j := range 3 {
					f := float32(e.hornuss[c][j] / 64.0)
					if err := validateF16(f); err != nil || f16ToF32(f32ToF16(f)) < 1e-8 {
						return formatErr("vardct", "invalid mode 1 dequant parameter")
					}
					bw.writeF16(f)
				}
			}
		case 2:
			if rows != 8 || cols != 8 {
				return formatErr("vardct", "mode 2 dequant requires 8x8 matrix")
			}
			for c := range 3 {
				for j := range 6 {
					f := float32(e.dct2[c][j] / 64.0)
					if err := validateF16(f); err != nil || f16ToF32(f32ToF16(f)) < 1e-8 {
						return formatErr("vardct", "invalid mode 2 dequant parameter")
					}
					bw.writeF16(f)
				}
			}
		case 3:
			if rows != 8 || cols != 8 {
				return formatErr("vardct", "mode 3 dequant requires 8x8 matrix")
			}
			for c := range 3 {
				for j := range 2 {
					f := float32(e.dct4Scale[c][j])
					if err := validateF16(f); err != nil || f16ToF32(f32ToF16(f)) < 1e-8 {
						return formatErr("vardct", "invalid mode 3 dequant scale")
					}
					bw.writeF16(f)
				}
			}
			if err := writeDctParams(bw, e.dp); err != nil {
				return err
			}
		case 4:
			if rows != 8 || cols != 8 {
				return formatErr("vardct", "mode 4 dequant requires 8x8 matrix")
			}
			for c := range 3 {
				f := float32(e.dct4x8Scale[c])
				if err := validateF16(f); err != nil || f16ToF32(f32ToF16(f)) < 1e-8 {
					return formatErr("vardct", "invalid mode 4 dequant scale")
				}
				bw.writeF16(f)
			}
			if err := writeDctParams(bw, e.dp); err != nil {
				return err
			}
		case 5:
			if rows != 8 || cols != 8 {
				return formatErr("vardct", "mode 5 dequant requires 8x8 matrix")
			}
			for c := range 3 {
				for j := range 9 {
					v := e.afv[c][j]
					if j < 6 {
						v /= 64.0
					}
					f := float32(v)
					if err := validateF16(f); err != nil || (j < 6 && f16ToF32(f32ToF16(f)) < 1e-8) {
						return formatErr("vardct", "invalid mode 5 dequant parameter")
					}
					bw.writeF16(f)
				}
			}
			if err := writeDctParams(bw, e.dp48); err != nil {
				return err
			}
			if err := writeDctParams(bw, e.dp44); err != nil {
				return err
			}
		case 6:
			if err := writeDctParams(bw, e.dp); err != nil {
				return err
			}
		case 7:
			if err := validateF16(e.rawDenom); err != nil || float64(f16ToF32(f32ToF16(e.rawDenom))) < 1e-8 {
				return formatErr("vardct", "invalid raw dequant denominator")
			}
			bw.writeF16(e.rawDenom)
			chans := make([]modularChannel, 3)
			size := rows * cols
			for c := range 3 {
				if len(e.rawMats[c]) < size {
					return formatErr("vardct", "raw dequant matrix truncated")
				}
				d := make([]int32, size)
				if rows == cols {
					for i := range size {
						if e.rawMats[c][i] <= 0 {
							return formatErr("vardct", "non-positive raw dequant matrix entry")
						}
						d[i] = e.rawMats[c][i]
					}
				} else {
					for y := range rows {
						for x := range cols {
							v := e.rawMats[c][y*cols+x]
							if v <= 0 {
								return formatErr("vardct", "non-positive raw dequant matrix entry")
							}
							d[x*rows+y] = v
						}
					}
				}
				chans[c] = modularChannel{w: rows, h: cols, data: d}
			}
			if err := encodeModularSubstream(bw, chans, false, 0, false); err != nil {
				return err
			}
		}
	}
	return nil
}

// writeDequantMatrices 将默认或含自定义8x8原始表的VarDCT反量化矩阵定义写入位流
// 入参: bw 位流写入器, raw8 可选自定义8x8原始反量化矩阵（nil表示全部默认）
// 返回: error 位流写入或Modular编码错误
func writeDequantMatrices(bw *bitWriter, raw8 *rawDequant8x8) error {
	if raw8 == nil {
		return writeDequantMatricesSpec(bw, nil)
	}
	var entries [17]customDequantEntry
	entries[0].mode = 7
	entries[0].rawDenom = raw8.denom
	for c := range 3 {
		entries[0].rawMats[c] = raw8.mats[c][:]
	}
	return writeDequantMatricesSpec(bw, &entries)
}

// buildHFPassClusterMap 为VarDCT高频系数分布构建按亮度/色度与非零计数分组的初始上下文聚类映射
// 入参: numPresets 高频预设数量, numBlockCtx 块上下文数量
// 返回: []uint8 从分布索引到聚类编号的映射表
func buildHFPassClusterMap(numPresets, numBlockCtx int) []uint8 {
	numDist := 495 * numPresets * numBlockCtx
	clusters := make([]uint8, numDist)
	for p := range numPresets {
		off := 495 * numBlockCtx * p
		pBase := uint8(min(p, 5) * 40)
		for bc := range numBlockCtx {
			isChroma := 0
			if bc >= 7 {
				isChroma = 1
			}
			for nzBin := range 37 {
				var g uint8
				switch {
				case nzBin == 0:
					g = 0
				case nzBin <= 2:
					g = 1
				case nzBin <= 5:
					g = 2
				case nzBin <= 11:
					g = 3
				case nzBin <= 21:
					g = 4
				default:
					g = 5
				}
				clusters[off+bc+numBlockCtx*nzBin] = pBase + uint8(isChroma*6) + g
			}
			base := off + 37*numBlockCtx + bc*458
			for k := range 458 {
				pair := k / 2
				prev := k & 1
				var g uint8
				switch {
				case pair < 31:
					if pair < 6 {
						g = 0
					} else if pair < 15 {
						g = 1
					} else {
						g = 2
					}
				case pair < 93:
					if pair < 50 {
						g = 3
					} else {
						g = 4
					}
				case pair < 152:
					g = 5
				default:
					g = 6
				}
				clusters[base+k] = pBase + 12 + uint8(isChroma*14) + g*2 + uint8(prev)
			}
		}
	}
	return clusters
}

// remapActiveClusters 根据实际出现的熵令牌压缩重编号活跃上下文聚类以减小直方图开销
// 入参: clusters 初始聚类映射表, streams 各分组的熵令牌切片列表
// 返回: []uint8 重编号后的紧凑聚类映射表, int 活跃聚类总数
func remapActiveClusters(clusters []uint8, streams [][]entropyToken) ([]uint8, int) {
	used := make([]bool, 256)
	for _, st := range streams {
		for _, t := range st {
			used[clusters[t.ctx]] = true
		}
	}
	var remap [256]uint8
	nextID := 0
	for c := range 256 {
		if used[c] {
			remap[c] = uint8(nextID)
			nextID++
		}
	}
	if nextID == 0 {
		out := make([]uint8, len(clusters))
		return out, 1
	}
	out := make([]uint8, len(clusters))
	for i, c := range clusters {
		if used[c] {
			out[i] = remap[c]
		}
	}
	return out, nextID
}

// writeFrameGlobalFeatures 按帧标志位依次将补丁、样条曲线与噪声合成参数写入帧全局位流
// 入参: bw 位流写入器, fh 当前帧头, hdr 码流头, feat 待编码的帧特征集合, baseCorrX X通道基础相关性系数, baseCorrB B通道基础相关性系数
// 返回: error 特征编码错误
func writeFrameGlobalFeatures(bw *bitWriter, fh *frameHeader, hdr *codestreamHeader, feat *frameFeaturesEncode, baseCorrX, baseCorrB float64) error {
	if feat == nil {
		return nil
	}
	if fh.flags&FlagPatches != 0 {
		if err := encodePatches(bw, feat.patches, hdr); err != nil {
			return err
		}
	}
	if fh.flags&FlagSplines != 0 {
		if err := encodeSplines(bw, feat.splines, baseCorrX, baseCorrB); err != nil {
			return err
		}
	}
	if fh.flags&FlagNoise != 0 && feat.noise != nil {
		encodeNoiseParams(bw, *feat.noise)
	}
	return nil
}

// extractLFInto 从变长DCT块的变换系数中反缩放并提取8x8网格级别的低频直流值写入目标切片
// 入参: coeffs 正向变换系数切片, out 目标低频直流切片, scratch 可选复用的临时缓冲, dctType 变长DCT类型编号
func extractLFInto(coeffs, out, scratch []float64, dctType int) {
	info := dctTypes[dctType]
	if !info.isLargeDCT || (info.coveredX == 1 && info.coveredY == 1) {
		out[0] = coeffs[0]
		return
	}
	cx := info.coeffCols / 8
	cy := info.coeffRows / 8
	n := cx * cy
	var scaledBuf [64]float64
	var scaled []float64
	var idctScratch []float64
	if n <= len(scaledBuf) {
		scaled = scaledBuf[:n]
		idctScratch = scratch
	} else if len(scratch) >= 3*n {
		scaled = scratch[:n]
		idctScratch = scratch[n:]
	} else {
		scaled = make([]float64, n)
		idctScratch = scratch
	}
	for y := range cy {
		sy := scaleF(y, info.coeffRows)
		for x := range cx {
			scaled[y*cx+x] = coeffs[y*info.coeffCols+x] / (scaleF(x, info.coeffCols) * sy)
		}
	}
	idct2DInto(scaled, out, info.coveredY, info.coveredX, idctScratch)
}

// extractLF 从变长DCT块的变换系数中反缩放并提取8x8网格级别的低频直流值
// 入参: coeffs 正向变换系数切片, dctType 变长DCT类型编号
// 返回: []float64 对应覆盖网格的低频直流系数切片
func extractLF(coeffs []float64, dctType int) []float64 {
	info := dctTypes[dctType]
	if !info.isLargeDCT || (info.coveredX == 1 && info.coveredY == 1) {
		return []float64{coeffs[0]}
	}
	out := make([]float64, info.coveredX*info.coveredY)
	extractLFInto(coeffs, out, nil, dctType)
	return out
}

// extractLFIntoF32 从单精度变长DCT块的变换系数中反缩放并提取8x8网格级别的低频直流值写入目标切片
// 入参: coeffs 单精度正向变换系数切片, out 单精度目标低频直流切片, scratch 可选复用的单精度临时缓冲, dctType 变长DCT类型编号
func extractLFIntoF32(coeffs, out, scratch []float32, dctType int) {
	info := dctTypes[dctType]
	if !info.isLargeDCT || (info.coveredX == 1 && info.coveredY == 1) {
		out[0] = coeffs[0]
		return
	}
	cx := info.coeffCols / 8
	cy := info.coeffRows / 8
	n := cx * cy
	sfRow := &llfScaleTableF32[bits.TrailingZeros(uint(info.coeffRows))-3]
	sfCol := &llfScaleTableF32[bits.TrailingZeros(uint(info.coeffCols))-3]
	if n == 2 {
		s0 := coeffs[0]
		s1 := coeffs[1] / sfCol[1]
		out[0] = s0 + s1
		out[1] = s0 - s1
		return
	}
	if n == 4 && cy == 2 && cx == 2 {
		s00 := coeffs[0]
		s01 := coeffs[1] / sfCol[1]
		s10 := coeffs[info.coeffCols] / sfRow[1]
		s11 := coeffs[info.coeffCols+1] / (sfRow[1] * sfCol[1])
		a0, a1 := s00+s01, s00-s01
		b0, b1 := s10+s11, s10-s11
		out[0] = a0 + b0
		out[1] = a1 + b1
		out[2] = a0 - b0
		out[3] = a1 - b1
		return
	}
	var scaledBuf [64]float32
	var scaled []float32
	var idctScratch []float32
	if n <= len(scaledBuf) {
		scaled = scaledBuf[:n]
		idctScratch = scratch
	} else if len(scratch) >= 3*n {
		scaled = scratch[:n]
		idctScratch = scratch[n:]
	} else {
		scaled = make([]float32, n)
		idctScratch = scratch
	}
	for y := range cy {
		invSY := float32(1.0) / sfRow[y]
		sOff := y * info.coeffCols
		dOff := y * cx
		for x := range cx {
			scaled[dOff+x] = coeffs[sOff+x] * (invSY / sfCol[x])
		}
	}
	idct2DIntoF32(scaled, out, info.coveredY, info.coveredX, idctScratch)
}

// buildInvGabKernels 根据三通道Gaborish权重通过16x16频域精确求逆预计算5x5对称逆卷积核
// 入参: weights 三通道Gaborish邻接与对角权重表
// 返回: [3]invGabKernel 三通道归一化逆Gaborish核参数
func buildInvGabKernels(weights [3][2]float32) [3]invGabKernel {
	const gridN = 16
	const invN2 = 1.0 / float64(gridN*gridN)
	var cos1, cos2 [gridN]float64
	for i := range gridN {
		a := 2.0 * math.Pi * float64(i) / float64(gridN)
		cos1[i] = math.Cos(a)
		cos2[i] = math.Cos(2.0 * a)
	}
	var out [3]invGabKernel
	for c := range 3 {
		w1 := float64(weights[c][0])
		w2 := float64(weights[c][1])
		denom := 1.0 + 4.0*w1 + 4.0*w2
		if math.Abs(denom) < 1e-6 {
			continue
		}
		invSum := 1.0 / denom
		wc := invSum
		wa := w1 * invSum
		wd := w2 * invSum
		minH := math.MaxFloat64
		var invH [gridN][gridN]float64
		for u := range gridN {
			cu := cos1[u]
			for v := range gridN {
				cv := cos1[v]
				hv := wc + 2.0*wa*(cu+cv) + 4.0*wd*cu*cv
				if hv < minH {
					minH = hv
				}
				invH[u][v] = hv
			}
		}
		if minH <= 0.05 {
			continue
		}
		var k00, k01, k11, k02, k12, k22 float64
		for u := range gridN {
			c1u, c2u := cos1[u], cos2[u]
			for v := range gridN {
				ih := invN2 / invH[u][v]
				c1v, c2v := cos1[v], cos2[v]
				k00 += ih
				k01 += ih * c1v
				k11 += ih * c1u * c1v
				k02 += ih * c2v
				k12 += ih * c1u * c2v
				k22 += ih * c2u * c2v
			}
		}
		sumK := k00 + 4.0*k01 + 4.0*k11 + 4.0*k02 + 8.0*k12 + 4.0*k22
		if math.Abs(sumK) < 1e-6 {
			continue
		}
		norm := 1.0 / sumK
		out[c] = invGabKernel{
			valid: true,
			k00:   float32(k00 * norm),
			k01:   float32(k01 * norm),
			k11:   float32(k11 * norm),
			k02:   float32(k02 * norm),
			k12:   float32(k12 * norm),
			k22:   float32(k22 * norm),
		}
	}
	return out
}

// invGaborishRowWithBorders 对单行执行5x5对称逆Gaborish滤波，拆分左右2像素镜像边界与中段无分支SIMD区域
// 入参: orig 源单通道平面, dst 目标单通道平面, w 平面宽度, h 平面高度, y 当前行索引, k 对称逆核参数
func invGaborishRowWithBorders(orig, dst []float32, w, h, y int, k invGabKernel) {
	rm2 := orig[mirrorCoord(y-2, h)*w:]
	rm1 := orig[mirrorCoord(y-1, h)*w:]
	r0 := orig[y*w:]
	rp1 := orig[mirrorCoord(y+1, h)*w:]
	rp2 := orig[mirrorCoord(y+2, h)*w:]
	dRow := dst[y*w : (y+1)*w]
	evalEdge := func(x int) float32 {
		xm2 := mirrorCoord(x-2, w)
		xm1 := mirrorCoord(x-1, w)
		xp1 := mirrorCoord(x+1, w)
		xp2 := mirrorCoord(x+2, w)
		s00 := r0[x]
		s01 := (r0[xm1] + r0[xp1]) + (rm1[x] + rp1[x])
		s11 := (rm1[xm1] + rm1[xp1]) + (rp1[xm1] + rp1[xp1])
		s02 := (r0[xm2] + r0[xp2]) + (rm2[x] + rp2[x])
		s12 := ((rm1[xm2] + rm1[xp2]) + (rp1[xm2] + rp1[xp2])) + ((rm2[xm1] + rm2[xp1]) + (rp2[xm1] + rp2[xp1]))
		s22 := (rm2[xm2] + rm2[xp2]) + (rp2[xm2] + rp2[xp2])
		return (((k.k00*s00 + k.k01*s01) + k.k11*s11) + k.k02*s02) + (k.k12*s12 + k.k22*s22)
	}
	if w < 5 {
		for x := range w {
			dRow[x] = evalEdge(x)
		}
		return
	}
	dRow[0] = evalEdge(0)
	dRow[1] = evalEdge(1)
	args := invGaborishRowArgs{
		rm2: &rm2[2],
		rm1: &rm1[2],
		r0:  &r0[2],
		rp1: &rp1[2],
		rp2: &rp2[2],
		dst: &dRow[2],
		n:   int64(w - 4),
		k00: k.k00,
		k01: k.k01,
		k11: k.k11,
		k02: k.k02,
		k12: k.k12,
		k22: k.k22,
	}
	invGaborishRowSIMD(&args)
	dRow[w-2] = evalEdge(w - 2)
	dRow[w-1] = evalEdge(w - 1)
}

// applyInverseGaborishWorkers 使用SIMD、对象池与多核行带并行对三通道平面执行逆Gaborish锐化
// 入参: planes 待原地锐化的三通道浮点平面, w 填充后平面宽度, h 填充后平面高度, rf 恢复滤波配置, workers 并发工作Goroutine数量
func applyInverseGaborishWorkers(planes [3][]float32, w, h int, rf RestorationFilter, workers int) {
	if w <= 0 || h <= 0 {
		return
	}
	kernels := defaultInvGabKernels
	if rf.GabCustom {
		kernels = buildInvGabKernels(rf.GabWeights)
	}
	var active [3]int
	nAct := 0
	for c := range 3 {
		if kernels[c].valid {
			active[nAct] = c
			nAct++
		}
	}
	if nAct == 0 {
		return
	}
	var tmpBuf [3]*float32Buf
	var tmp [3][]float32
	for i := range nAct {
		c := active[i]
		tmpBuf[c] = getFilterBuf(w * h)
		tmp[c] = tmpBuf[c].data
	}
	defer func() {
		for i := range nAct {
			putFilterBuf(tmpBuf[active[i]])
		}
	}()
	totalRows := nAct * h
	nw := normalizeWorkers(workers)
	if nw > 1 && totalRows*w >= 32768 {
		if maxW := (totalRows * w) / 16384; nw > maxW {
			nw = maxW
		}
		if nw > totalRows {
			nw = totalRows
		}
	} else {
		nw = 1
	}
	runRange := func(r0, r1 int) {
		for idx := r0; idx < r1; idx++ {
			c := active[idx/h]
			y := idx % h
			invGaborishRowWithBorders(planes[c], tmp[c], w, h, y, kernels[c])
		}
	}
	if nw <= 1 {
		runRange(0, totalRows)
	} else {
		var wg sync.WaitGroup
		wg.Add(nw - 1)
		for wi := 1; wi < nw; wi++ {
			s := wi * totalRows / nw
			e := (wi + 1) * totalRows / nw
			go func(r0, r1 int) {
				runRange(r0, r1)
				wg.Done()
			}(s, e)
		}
		runRange(0, totalRows/nw)
		wg.Wait()
	}
	for i := range nAct {
		c := active[i]
		copy(planes[c], tmp[c])
	}
}

// applyInverseGaborish 在VarDCT编码前用5x5频域精确逆核对三通道平面执行逆Gaborish锐化以抵消解码滤波平滑
// 入参: planes 待原地锐化的三通道浮点平面, w 填充后平面宽度, h 填充后平面高度, rf 恢复滤波配置
func applyInverseGaborish(planes [3][]float32, w, h int, rf RestorationFilter) {
	applyInverseGaborishWorkers(planes, w, h, rf, 0)
}

// runBandWorkers 将连续区间[0,total)按每任务最小步长拆分为粗粒度条带并发执行以降低短任务调度开销
// 入参: ctx 取消控制Context, workers 并发上限, total 任务总数, minPerWorker 单条带最小任务数, fn 按条带[start,end)执行的回调函数
// 返回: error Context取消错误
func runBandWorkers(ctx context.Context, workers, total, minPerWorker int, fn func(start, end int)) error {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return err
	}
	if total <= 0 {
		return nil
	}
	nw := normalizeWorkers(workers)
	if minPerWorker > 1 {
		if maxW := total / minPerWorker; nw > maxW {
			nw = maxW
		}
	}
	if nw > total {
		nw = total
	}
	if nw <= 1 {
		fn(0, total)
		return ctx.Err()
	}
	var wg sync.WaitGroup
	wg.Add(nw - 1)
	for wi := 1; wi < nw; wi++ {
		s := wi * total / nw
		e := (wi + 1) * total / nw
		go func(a, b int) {
			fn(a, b)
			wg.Done()
		}(s, e)
	}
	fn(0, total/nw)
	wg.Wait()
	return ctx.Err()
}

// distanceFromOptions 根据编码选项中的Butteraugli距离或质量分计算目标失真距离
// 入参: opts 编码选项配置
// 返回: float64 计算得到的目标Butteraugli距离
func distanceFromOptions(opts EncodeOptions) float64 {
	if opts.Distance > 0 {
		d := float64(opts.Distance)
		if math.IsNaN(d) {
			return 1.0
		}
		if math.IsInf(d, 1) || d > 25.0 {
			return 25.0
		}
		return d
	}
	if opts.Quality > 0 {
		return float64(DistanceFromQuality(opts.Quality))
	}
	return 1.0
}

// blockRectVariance 计算浮点图像平面指定矩形区域内的像素方差用于变长块划分决策
// 入参: plane 浮点像素平面, stride 平面行跨度, px0 区域左上角X坐标, py0 区域左上角Y坐标, w 区域宽度, h 区域高度
// 返回: float64 区域内像素的总体方差
func blockRectVariance(plane []float32, stride, px0, py0, w, h int) float64 {
	var sum, sumSq float64
	n := float64(w * h)
	for dy := range h {
		row := plane[(py0+dy)*stride+px0 : (py0+dy)*stride+px0+w]
		for _, v := range row {
			fv := float64(v)
			sum += fv
			sumSq += fv * fv
		}
	}
	mean := sum / n
	v := sumSq/n - mean*mean
	if v < 0 {
		return 0
	}
	return v
}

// computeBlockMasking 计算亮度块内高频局部梯度均方根、峰值梯度与平均亮度用于感知遮蔽量化建模
// 入参: plane 亮度浮点像素平面, stride 平面行跨度, px0 区域左上角X坐标, py0 区域左上角Y坐标, w 区域宽度, h 区域高度
// 返回: float64 高频梯度均方根, float64 最大局部梯度, float64 平均亮度值
func computeBlockMasking(plane []float32, stride, px0, py0, w, h int) (hfGrad, peakGrad, yMean float64) {
	step := 1
	if w*h > 256 {
		step = 2
	}
	var sumY, sumG2 float64
	cntY, cntG := 0, 0
	for dy := 0; dy < h; dy += step {
		row := plane[(py0+dy)*stride+px0 : (py0+dy)*stride+px0+w]
		var nextRow []float32
		if dy+1 < h {
			nextRow = plane[(py0+dy+1)*stride+px0 : (py0+dy+1)*stride+px0+w]
		}
		for dx := 0; dx < w; dx += step {
			v := float64(row[dx])
			sumY += v
			cntY++
			if dx+1 < w {
				g := math.Abs(float64(row[dx+1]) - v)
				sumG2 += g * g
				if g > peakGrad {
					peakGrad = g
				}
				cntG++
			}
			if nextRow != nil {
				g := math.Abs(float64(nextRow[dx]) - v)
				sumG2 += g * g
				if g > peakGrad {
					peakGrad = g
				}
				cntG++
			}
		}
	}
	if cntY > 0 {
		yMean = sumY / float64(cntY)
	}
	if cntG > 0 {
		hfGrad = math.Sqrt(sumG2 / float64(cntG))
	}
	return hfGrad, peakGrad, yMean
}

// computeAdaptiveQuantAndSharp 结合局部方差、纹理遮蔽与变换块策略计算连续量化乘数与8级EPF锐度值
// 入参: baseHFMul 帧基准高频量化乘数, v8 区域加权方差, hfGrad 区域高频梯度均方根, peakGrad 区域峰值梯度, yMean 区域平均亮度, dt 选定VarDCT块类型, isYCbCr 是否为YCbCr编码
// 返回: int32 块高频量化乘数（1至256）, int32 8级EPF锐度值（0至7）
func computeAdaptiveQuantAndSharp(baseHFMul int32, v8, hfGrad, peakGrad, yMean float64, dt uint8, isYCbCr bool) (int32, int32) {
	info := dctTypes[dt]
	area := info.coveredX * info.coveredY
	qFactor := 1.0
	if area >= 4 {
		qFactor = 1.15
		if area >= 16 {
			qFactor = 1.24
		}
	} else {
		mask := 1.0 / (1.0 + 4.5*hfGrad)
		edgeRatio := peakGrad / (hfGrad + 1e-4)
		edgeBoost := 0.0
		if edgeRatio > 2.0 {
			edgeBoost = 0.18 * math.Min(1.0, (edgeRatio-2.0)/3.0)
		}
		flatBoost := 0.0
		if v8 < 0.0006 {
			flatBoost = 0.16 * (1.0 - v8/0.0006)
		}
		qFactor = 0.68 + 0.42*mask + edgeBoost + flatBoost
		if !isYCbCr && (yMean < 0.08 || yMean > 0.88) {
			qFactor *= 0.94
		}
		if qFactor < 0.68 {
			qFactor = 0.68
		} else if qFactor > 1.32 {
			qFactor = 1.32
		}
	}
	mul := int32(math.Round(float64(baseHFMul) * qFactor))
	if mul < 1 {
		mul = 1
	} else if mul > 256 {
		mul = 256
	}
	var sh int32
	switch {
	case !info.isLargeDCT:
		if hfGrad > 0.12 {
			sh = 0
		} else if hfGrad > 0.05 {
			sh = 1
		} else {
			sh = 2
		}
	case area >= 16:
		sh = 7
	case area >= 4:
		if hfGrad < 0.006 {
			sh = 7
		} else {
			sh = 6
		}
	case area >= 2:
		if hfGrad < 0.008 {
			sh = 6
		} else {
			sh = 5
		}
	default:
		switch {
		case hfGrad > 0.14 || v8 > 0.08:
			sh = 0
		case hfGrad > 0.08 || v8 > 0.035:
			sh = 1
		case hfGrad > 0.045 || v8 > 0.015:
			sh = 2
		case hfGrad > 0.024 || v8 > 0.005:
			sh = 3
		case hfGrad > 0.012 || v8 > 0.0018:
			sh = 4
		case hfGrad > 0.005 || v8 > 0.0005:
			sh = 5
		default:
			sh = 6
		}
	}
	return mul, sh
}

// selectBestSmallDCT 在高方差8x8细节块上按量化率失真代价优选8x8与各类子块变换类型
// 入参: yPlane 亮度平面, stride 平面行跨度, px0 块左上角X坐标, py0 块左上角Y坐标, v8 块方差, dm 反量化矩阵集合, mulY 亮度量化基准步长, qbY 亮度偏置因子, qbn 高幅值偏置分子, effort 编码努力等级
// 返回: uint8 率失真代价最优的8x8级变换类型编号
func selectBestSmallDCT(yPlane []float32, stride, px0, py0 int, v8 float64, dm *dequantMatrices, mulY, qbY, qbn float64, effort int) uint8 {
	var samp [64]float64
	var meanY float64
	for dy := range 8 {
		row := yPlane[(py0+dy)*stride+px0 : (py0+dy)*stride+px0+8]
		for dx := range 8 {
			v := float64(row[dx])
			samp[dy*8+dx] = v
			meanY += v
		}
	}
	meanY /= 64.0
	var maxDev, sumDev float64
	for _, v := range samp {
		d := math.Abs(v - meanY)
		sumDev += d
		if d > maxDev {
			maxDev = d
		}
	}
	var candsBuf [10]uint8
	cands := candsBuf[:0]
	cands = append(cands, dct8x8)
	vt := blockRectVariance(yPlane, stride, px0, py0, 8, 4)
	vb := blockRectVariance(yPlane, stride, px0, py0+4, 8, 4)
	vl := blockRectVariance(yPlane, stride, px0, py0, 4, 8)
	vr := blockRectVariance(yPlane, stride, px0+4, py0, 4, 8)
	if vt+vb < v8*0.85 {
		cands = append(cands, dct4x8)
	}
	if vl+vr < v8*0.85 {
		cands = append(cands, dct8x4)
	}
	if v8 > 0.05 {
		cands = append(cands, dct4x4)
	}
	if effort >= 9 {
		q0 := blockRectVariance(yPlane, stride, px0, py0, 4, 4)
		q1 := blockRectVariance(yPlane, stride, px0+4, py0, 4, 4)
		q2 := blockRectVariance(yPlane, stride, px0, py0+4, 4, 4)
		q3 := blockRectVariance(yPlane, stride, px0+4, py0+4, 4, 4)
		qs := [4]float64{q0, q1, q2, q3}
		maxQ := 0
		sumQ := q0 + q1 + q2 + q3
		for qi := 1; qi < 4; qi++ {
			if qs[qi] > qs[maxQ] {
				maxQ = qi
			}
		}
		if qs[maxQ] > 0.015 && qs[maxQ] > sumQ*0.58 {
			cands = append(cands, uint8(dctAFV0+maxQ))
		}
		if v8 > 0.07 {
			cands = append(cands, dct2x2)
		}
		if maxDev > 0.25 && maxDev > (sumDev/64.0)*3.2 {
			cands = append(cands, dctHornuss)
		}
	}
	if len(cands) == 1 {
		return dct8x8
	}
	evalCost := func(dt uint8) float64 {
		info := dctTypes[dt]
		var coeffs [64]float64
		samplesToTransformCoeffsInto(samp[:], coeffs[:], nil, int(dt))
		dq := dm.matrix(info.quantIdx, 1)
		var qCoeffs [64]float64
		qCoeffs[0] = coeffs[0]
		nz := 0
		bitsEst := 0.0
		for pos := 1; pos < 64; pos++ {
			step := mulY * dq[pos]
			qv := quantizeACCoeff(coeffs[pos], step, qbY, qbn)
			if qv != 0 {
				qCoeffs[pos] = dequantizeACCoeff(qv, step, qbY, qbn)
				nz++
				av := qv
				if av < 0 {
					av = -av
				}
				bitsEst += 2.2 + math.Log2(float64(av)+1.0)
			}
		}
		var rec [64]float64
		transformCoeffsToSamplesInto(qCoeffs[:], rec[:], int(dt), nil)
		sse := 0.0
		for i := range 64 {
			d := samp[i] - rec[i]
			sse += d * d
		}
		lambda := (mulY * mulY) * 1.4e-5
		if dt != dct8x8 {
			bitsEst += 1.5
		}
		return sse + lambda*(bitsEst+float64(nz)*0.8)
	}
	baseCost := evalCost(dct8x8)
	bestDT := uint8(dct8x8)
	bestCost := baseCost * 0.97
	for _, dt := range cands[1:] {
		cost := evalCost(dt)
		if cost < bestCost {
			bestCost = cost
			bestDT = dt
		}
	}
	return bestDT
}

// pruneTailACCoeffsInv 按扫描顺序与倒数步长表无除法倒序裁剪高频块尾部孤立微弱正负1系数以节省游程比特
// 入参: raw 原始浮点变换系数, invDQ 对应通道反量化步长倒数矩阵, qArr 待就地裁剪的量化整数系数, order 系数扫描顺序表, numBlocks 覆盖的8x8块数, invMul 通道量化步长乘数倒数, qb 偏置因子
// 返回: bool 裁剪后是否仍存在非零交流系数
func pruneTailACCoeffsInv(raw, invDQ []float64, qArr []int32, order []uint32, numBlocks int, invMul, qb float64) bool {
	size := len(order)
	lastK := size - 1
	for lastK >= numBlocks && qArr[order[lastK]] == 0 {
		lastK--
	}
	qbThresh := qb + 0.28
	for lastK >= numBlocks {
		pos := order[lastK]
		qv := qArr[pos]
		if qv != 1 && qv != -1 {
			break
		}
		invStep := invMul * invDQ[pos]
		if invStep <= 0 {
			break
		}
		absRaw := math.Abs(raw[pos] * invStep)
		prevK := lastK - 1
		for prevK >= numBlocks && qArr[order[prevK]] == 0 {
			prevK--
		}
		zeroGap := lastK - prevK - 1
		thresh := 0.72
		if zeroGap >= 6 {
			thresh = 0.80
		}
		if absRaw < thresh && absRaw < qbThresh {
			qArr[pos] = 0
			lastK = prevK
			continue
		}
		break
	}
	return lastK >= numBlocks
}

// pruneTailACCoeffsInvF32 按扫描顺序与单精度倒数步长表倒序裁剪高频块尾部孤立微弱正负1系数以节省游程比特
// 入参: raw 单精度原始变换系数, invDQ 对应通道单精度反量化步长倒数矩阵, qArr 待就地裁剪的量化整数系数, order 系数扫描顺序表, numBlocks 覆盖的8x8块数, invMul 通道量化步长乘数倒数, qb 偏置因子
// 返回: bool 裁剪后是否仍存在非零交流系数
func pruneTailACCoeffsInvF32(raw, invDQ []float32, qArr []int32, order []uint32, numBlocks int, invMul, qb float32) bool {
	size := len(order)
	lastK := size - 1
	for lastK >= numBlocks && qArr[order[lastK]] == 0 {
		lastK--
	}
	qbThresh := qb + 0.28
	for lastK >= numBlocks {
		pos := order[lastK]
		qv := qArr[pos]
		if qv != 1 && qv != -1 {
			break
		}
		invStep := invMul * invDQ[pos]
		if invStep <= 0 {
			break
		}
		absRaw := raw[pos] * invStep
		if absRaw < 0 {
			absRaw = -absRaw
		}
		prevK := lastK - 1
		for prevK >= numBlocks && qArr[order[prevK]] == 0 {
			prevK--
		}
		zeroGap := lastK - prevK - 1
		var thresh float32 = 0.72
		if zeroGap >= 6 {
			thresh = 0.80
		}
		if absRaw < thresh && absRaw < qbThresh {
			qArr[pos] = 0
			lastK = prevK
			continue
		}
		break
	}
	return lastK >= numBlocks
}

// buildPassOrders 根据单个Pass的系数非零活跃度统计为高频扫描组构建自适应系数扫描顺序与Lehmer置换表
// 入参: vd VarDCT帧数据结构, passCoeffs 当前Pass各通道块量化系数, effort 编码努力等级
// 返回: uint32 启用的自定义扫描顺序位掩码, [13][3][]uint32 各扫描组及通道最终系数顺序, [13][3][]int 对应自然序的置换表
func buildPassOrders(vd *vardctFrameData, passCoeffs [3][][]int32, effort int) (uint32, [13][3][]uint32, [13][3][]int) {
	var orders [13][3][]uint32
	var perms [13][3][]int
	if effort < 7 {
		return 0, orders, perms
	}
	var blkCount [13]int
	var freq [13][3][]uint64
	if vd.anySub {
		nat := naturalCoeffOrder(0)
		sz := len(nat)
		for c := range 3 {
			freq[0][c] = make([]uint64, sz)
			for _, qArr := range passCoeffs[c] {
				if qArr == nil {
					continue
				}
				if c == 1 {
					blkCount[0]++
				}
				for k := 1; k < sz; k++ {
					if qArr[nat[k]] != 0 {
						freq[0][c][k]++
					}
				}
			}
		}
	} else {
		for by := range vd.blocksH {
			for bx := range vd.blocksW {
				bi := by*vd.blocksW + bx
				meta := vd.blockMeta[bi]
				if !meta.isStart {
					continue
				}
				info := dctTypes[meta.dctType]
				oid := info.orderID
				blkCount[oid]++
				nat := naturalCoeffOrder(oid)
				sz := len(nat)
				skip := sz / 64
				for c := range 3 {
					qArr := passCoeffs[c][bi]
					if qArr == nil {
						continue
					}
					if freq[oid][c] == nil {
						freq[oid][c] = make([]uint64, sz)
					}
					fc := freq[oid][c]
					for k := skip; k < sz; k++ {
						if qArr[nat[k]] != 0 {
							fc[k]++
						}
					}
				}
			}
		}
	}
	var usedOrders uint32
	for b := range 13 {
		if blkCount[b] < 128 {
			continue
		}
		nat := naturalCoeffOrder(b)
		sz := len(nat)
		skip := sz / 64
		var candPerm [3][]int
		var candOrd [3][]uint32
		totalSaved := 0.0
		anyChanged := false
		for c := range 3 {
			perm := make([]int, sz)
			for i := range sz {
				perm[i] = i
			}
			fc := freq[b][c]
			if fc != nil {
				tail := perm[skip:]
				sort.SliceStable(tail, func(i, j int) bool {
					return fc[tail[i]] > fc[tail[j]]
				})
				for i := skip; i < sz; i++ {
					origK := perm[i]
					if origK != i {
						anyChanged = true
					}
					totalSaved += float64(origK-i) * float64(fc[origK])
				}
			}
			ord := make([]uint32, sz)
			for i := range sz {
				ord[i] = nat[perm[i]]
			}
			candPerm[c] = perm
			candOrd[c] = ord
		}
		if anyChanged && totalSaved > float64(sz)*96.0 {
			usedOrders |= 1 << b
			perms[b] = candPerm
			orders[b] = candOrd
		}
	}
	return usedOrders, orders, perms
}

// quantizeACCoeffInv 使用预计算步长倒数与死区早退执行单个VarDCT交流系数无除法最小误差量化
// 入参: val 原始浮点交流系数, invStep 反量化步长倒数, qb 绝对值为1时的偏置因子, qbn 高幅值偏置分子, biasLUT |qv|<=64偏置查表
// 返回: int32 量化后的有符号整数系数
func quantizeACCoeffInv(val, invStep, qb, qbn float64, biasLUT *[129]float64) int32 {
	raw := val * invStep
	absRaw := math.Abs(raw)
	if !(absRaw >= 0.56) {
		return 0
	}
	return quantizeACCoeffSlow(raw, absRaw, qb, qbn, biasLUT)
}

// quantizeACCoeffSlow 对通过死区筛查的VarDCT交流系数执行基于偏置查表的最小误差量化
// 入参: raw 归一化原始系数, absRaw 归一化系数绝对值, qb 绝对值为1时的偏置因子, qbn 高幅值偏置分子, biasLUT |qv|<=64偏置查表
// 返回: int32 量化后的有符号整数系数
func quantizeACCoeffSlow(raw, absRaw, qb, qbn float64, biasLUT *[129]float64) int32 {
	if math.IsInf(raw, 0) {
		return 0
	}
	neg := raw < 0
	if absRaw < 1.5 {
		e0 := absRaw
		e1 := math.Abs(absRaw - qb)
		e2 := math.Abs(absRaw - (2.0 - qbn*0.5))
		if e0 <= e1 && e0 <= e2 {
			return 0
		}
		if e1 <= e2 {
			if neg {
				return -1
			}
			return 1
		}
		if neg {
			return -2
		}
		return 2
	}
	est := math.Round(absRaw + qbn/absRaw)
	if est < 1 {
		est = 1
	}
	const maxQ = float64(math.MaxInt32 - 2)
	if est > maxQ {
		est = maxQ
	}
	estI := int32(est)
	bestQ := estI
	bestErr := math.MaxFloat64
	for cand := max(int32(1), estI-1); cand <= estI+1; cand++ {
		var qf float64
		if cand <= 64 {
			qf = biasLUT[cand+64]
		} else {
			qf = float64(cand) - qbn/float64(cand)
		}
		e := math.Abs(absRaw - qf)
		if e < bestErr {
			bestErr = e
			bestQ = cand
		}
	}
	if neg {
		return -bestQ
	}
	return bestQ
}

// dequantizeACCoeffLUT 使用|qv|<=64偏置查表无除法将单个量化整数交流系数还原为浮点值
// 入参: qv 量化整数交流系数, step 反量化步长, qbn 高幅值偏置分子, biasLUT |qv|<=64偏置查表
// 返回: float64 反量化后的浮点交流系数
func dequantizeACCoeffLUT(qv int32, step, qbn float64, biasLUT *[129]float64) float64 {
	if qv == 0 {
		return 0
	}
	var qf float64
	if uint32(qv+64) <= 128 {
		qf = biasLUT[qv+64]
	} else {
		f := float64(qv)
		qf = f - qbn/f
	}
	return qf * step
}

// dequantizeACCoeffLUTF32 使用单精度|qv|<=64偏置查表无除法将单个量化整数交流系数还原为单精度浮点值
// 入参: qv 量化整数交流系数, step 单精度反量化步长, qbn 单精度高幅值偏置分子, biasLUT 单精度|qv|<=64偏置查表
// 返回: float32 反量化后的单精度浮点交流系数
func dequantizeACCoeffLUTF32(qv int32, step, qbn float32, biasLUT *[129]float32) float32 {
	if qv == 0 {
		return 0
	}
	var qf float32
	if uint32(qv+64) <= 128 {
		qf = biasLUT[qv+64]
	} else {
		f := float32(qv)
		qf = f - qbn/f
	}
	return qf * step
}

// quantizeACBlockF32 使用SIMD单精度8路死区量化内核对整块VarDCT交流系数执行可选CfL融合量化与大系数哨兵精算
// 入参: raw 单精度变换系数, invDQ 单精度反量化步长倒数矩阵, recY 可选单精度重建亮度交流系数（非空时先减kCfL*recY）, resOut 可选单精度CfL残差写出切片, qOut 目标量化整数切片, cCols 系数矩阵列数, cRows 系数矩阵行数, lfx 低频区宽度, lfy 低频区高度, invMul 通道量化乘数倒数, kCfL CfL预测斜率, qb 绝对值为1偏置因子, qbn 高幅值偏置分子, biasLUT64 双精度偏置查找表
// 返回: bool 是否存在任意非零交流量化系数
func quantizeACBlockF32(
	raw, invDQ, recY, resOut []float32,
	qOut []int32,
	cCols, cRows, lfx, lfy int,
	invMul, kCfL, qb, qbn float32,
	biasLUT64 *[129]float64,
) bool {
	size := cCols * cRows
	t01 := 0.5 * qb
	t12 := 0.5 * (qb + 2.0 - 0.5*qbn)
	args := quantACBlockF32Args{
		raw:      &raw[0],
		invDQ:    &invDQ[0],
		qOut:     &qOut[0],
		n:        int64(size),
		invMul:   invMul,
		kCfL:     kCfL,
		t01:      t01,
		t12:      t12,
		deadZone: 0.56,
	}
	if recY != nil {
		args.recY = &recY[0]
		if resOut != nil {
			args.resOut = &resOut[0]
		}
	}
	if lfx == 1 && lfy == 1 {
		savedRaw0 := raw[0]
		raw[0] = 0
		var savedRec0 float32
		if recY != nil {
			savedRec0 = recY[0]
			recY[0] = 0
		}
		flags := quantizeACBlockF32SIMD(&args)
		raw[0] = savedRaw0
		if recY != nil {
			recY[0] = savedRec0
		}
		qOut[0] = 0
		if (flags & 2) == 0 {
			return (flags & 1) != 0
		}
		anyNZ := (flags & 1) != 0
		qb64, qbn64 := float64(qb), float64(qbn)
		for pos := 1; pos < size; pos++ {
			if qOut[pos] != math.MinInt32 {
				continue
			}
			v := raw[pos]
			if recY != nil {
				v -= kCfL * recY[pos]
			}
			rn := float64(v) * float64(invMul*invDQ[pos])
			qv := quantizeACCoeffSlow(rn, math.Abs(rn), qb64, qbn64, biasLUT64)
			qOut[pos] = qv
			if qv != 0 {
				anyNZ = true
			}
		}
		return anyNZ
	}
	flags := quantizeACBlockF32SIMD(&args)
	for y := range lfy {
		rOff := y * cCols
		for x := range lfx {
			qOut[rOff+x] = 0
		}
	}
	if flags == 0 {
		return false
	}
	if (flags & 2) == 0 {
		for y := range cRows {
			rOff := y * cCols
			xStart := 0
			if y < lfy {
				xStart = lfx
			}
			for x := xStart; x < cCols; x++ {
				if qOut[rOff+x] != 0 {
					return true
				}
			}
		}
		return false
	}
	anyNZ := false
	qb64, qbn64 := float64(qb), float64(qbn)
	for y := range cRows {
		rOff := y * cCols
		xStart := 0
		if y < lfy {
			xStart = lfx
		}
		for x := xStart; x < cCols; x++ {
			pos := rOff + x
			qv := qOut[pos]
			if qv == 0 {
				continue
			}
			if qv == math.MinInt32 {
				v := raw[pos]
				if recY != nil {
					v -= kCfL * recY[pos]
				}
				rn := float64(v) * float64(invMul*invDQ[pos])
				qv = quantizeACCoeffSlow(rn, math.Abs(rn), qb64, qbn64, biasLUT64)
				qOut[pos] = qv
				if qv == 0 {
					continue
				}
			}
			anyNZ = true
		}
	}
	return anyNZ
}

// quantizeACCoeff 结合死区阈值与反量化偏置模型对单个VarDCT交流系数执行最小误差量化
// 入参: val 原始浮点交流系数, step 反量化步长, qb 绝对值为1时的偏置因子, qbn 高幅值偏置分子
// 返回: int32 量化后的有符号整数系数
func quantizeACCoeff(val, step, qb, qbn float64) int32 {
	if step <= 0 {
		return 0
	}
	if math.Abs(val) < 0.5599*step {
		return 0
	}
	raw := val / step
	if math.IsNaN(raw) || math.IsInf(raw, 0) {
		return 0
	}
	absRaw := math.Abs(raw)
	if absRaw < 0.56 {
		return 0
	}
	sign := 1.0
	if raw < 0 {
		sign = -1.0
	}
	if absRaw < 1.5 {
		e0 := absRaw
		e1 := math.Abs(absRaw - qb)
		e2 := math.Abs(absRaw - (2.0 - qbn/2.0))
		if e0 <= e1 && e0 <= e2 {
			return 0
		}
		if e1 <= e2 {
			return int32(sign)
		}
		return int32(2 * sign)
	}
	est := math.Round(absRaw + qbn/absRaw)
	if est < 1 {
		est = 1
	}
	const maxQ = float64(math.MaxInt32 - 2)
	if est > maxQ {
		est = maxQ
	}
	estI := int32(est)
	bestQ := estI
	bestErr := math.MaxFloat64
	for cand := max(int32(1), estI-1); cand <= estI+1; cand++ {
		var qf float64
		if cand == 1 {
			qf = qb
		} else {
			qf = float64(cand) - qbn/float64(cand)
		}
		e := math.Abs(absRaw - qf)
		if e < bestErr {
			bestErr = e
			bestQ = cand
		}
	}
	if sign < 0 {
		return -bestQ
	}
	return bestQ
}

// dequantizeACCoeff 按JXL量化偏置公式将单个量化整数交流系数还原为浮点值
// 入参: qv 量化整数交流系数, step 反量化步长, qb 绝对值为1时的偏置因子, qbn 高幅值偏置分子
// 返回: float64 反量化后的浮点交流系数
func dequantizeACCoeff(qv int32, step, qb, qbn float64) float64 {
	if qv == 0 {
		return 0
	}
	qf := float64(qv)
	if qv == 1 || qv == -1 {
		qf *= qb
	} else {
		qf -= qbn / qf
	}
	return qf * step
}

// collectPassGroupTokens 收集单个VarDCT高频分组在某一Pass内的非零计数与交流系数熵编码令牌并写入复用缓冲
// 入参: vd VarDCT帧数据结构, fh 当前帧头, groupIdx 当前分组索引, passCoeffs 当前Pass各通道块量化系数, orders 当前Pass各扫描组与通道的系数扫描顺序, presetOffset 高频预设上下文偏移量, dst 可选预分配目标令牌切片缓冲
// 返回: []entropyToken 收集得到的有序熵令牌切片
func collectPassGroupTokens(vd *vardctFrameData, fh *frameHeader, groupIdx int, passCoeffs [3][][]int32, orders *[13][3][]uint32, presetOffset int, dst []entropyToken) []entropyToken {
	codedW, codedH := fh.codedSize()
	gd := fh.groupDim()
	gxCount := (codedW + gd - 1) / gd
	gx := groupIdx % gxCount
	gy := groupIdx / gxCount
	x0 := gx * gd
	y0 := gy * gd
	gw := min(gd, codedW-x0)
	gh := min(gd, codedH-y0)
	bx0 := x0 / 8
	by0 := y0 / 8
	gbw := (gw + 7) / 8
	gbh := (gh + 7) / 8
	maxHS := max(vd.chanHShift[0], max(vd.chanHShift[1], vd.chanHShift[2]))
	maxVS := max(vd.chanVShift[0], max(vd.chanVShift[1], vd.chanVShift[2]))
	if vd.anySub {
		gbw = ((gbw + (1 << maxHS) - 1) >> maxHS) << maxHS
		gbh = ((gbh + (1 << maxVS) - 1) >> maxVS) << maxVS
	}
	nbBlockCtx := vd.bctx.numBlockCtx
	useLF := fh.flags&FlagUseLFFrame != 0
	var nzGrid [3][]int
	var nzW [3]int
	var nzLen [3]int
	totNZ := 0
	for c := range 3 {
		nw := (gbw + (1 << vd.chanHShift[c]) - 1) >> vd.chanHShift[c]
		nh := (gbh + (1 << vd.chanVShift[c]) - 1) >> vd.chanVShift[c]
		nzW[c] = nw
		nzLen[c] = nw * nh
		totNZ += nzLen[c]
	}
	var nzStack [3072]int
	var nzFlat []int
	if totNZ <= len(nzStack) {
		nzFlat = nzStack[:totNZ]
	} else {
		nzFlat = make([]int, totNZ)
	}
	nzOff := 0
	for c := range 3 {
		nzGrid[c] = nzFlat[nzOff : nzOff+nzLen[c]]
		nzOff += nzLen[c]
	}
	var tokens []entropyToken
	if dst != nil {
		tokens = dst[:0]
	} else {
		tokens = make([]entropyToken, 0, gbw*gbh*24)
	}
	chanOrder := [3]int{1, 0, 2}
	for by := range gbh {
		for bx := range gbw {
			meta := vd.blockMeta[(by0+by)*vd.blocksW+(bx0+bx)]
			if !meta.isStart {
				continue
			}
			info := dctTypes[meta.dctType]
			numBlocks := info.coveredX * info.coveredY
			nbShift := uint(bits.TrailingZeros(uint(numBlocks)))
			nbMask := numBlocks - 1
			size := numBlocks * 64
			for _, c := range chanOrder {
				order := orders[info.orderID][c]
				if order == nil {
					order = naturalCoeffOrder(info.orderID)
				}
				hs := vd.chanHShift[c]
				vs := vd.chanVShift[c]
				if (bx&((1<<hs)-1)) != 0 || (by&((1<<vs)-1)) != 0 {
					continue
				}
				cbx := bx >> hs
				cby := by >> vs
				gcx := (bx0 + bx) >> hs
				gcy := (by0 + by) >> vs
				var qdc [3]int32
				if !useLF {
					for cc := range 3 {
						qcx := (bx0 + bx) >> vd.chanHShift[cc]
						qcy := (by0 + by) >> vd.chanVShift[cc]
						qdc[cc] = vd.lfQuant[cc][qcy*vd.lfBlocksW[cc]+qcx]
					}
				}
				qfMul := meta.hfMul
				bCtx := vd.bctx.blockContext(c, info.orderID, qfMul, qdc, useLF)
				nw := nzW[c]
				var predNZ int
				if cbx == 0 && cby == 0 {
					predNZ = 32
				} else if cbx == 0 {
					predNZ = nzGrid[c][(cby-1)*nw+cbx]
				} else if cby == 0 {
					predNZ = nzGrid[c][cby*nw+cbx-1]
				} else {
					predNZ = (nzGrid[c][(cby-1)*nw+cbx] + nzGrid[c][cby*nw+cbx-1] + 1) >> 1
				}
				var nzCtx int
				if predNZ < 8 {
					nzCtx = bCtx + nbBlockCtx*predNZ
				} else {
					nzCtx = bCtx + nbBlockCtx*(4+(predNZ>>1))
				}
				blkIdx := gcy*vd.lfBlocksW[c] + gcx
				qArr := passCoeffs[c][blkIdx]
				nz := 0
				if qArr != nil {
					for k := numBlocks; k < size; k++ {
						if qArr[order[k]] != 0 {
							nz++
						}
					}
				}
				tokens = append(tokens, entropyToken{ctx: uint16(nzCtx + presetOffset), val: uint32(nz)})
				avgNZ := (nz + nbMask) >> nbShift
				if numBlocks == 1 {
					nzGrid[c][cby*nw+cbx] = avgNZ
				} else {
					for dy := range info.coveredY {
						for dx := range info.coveredX {
							nzGrid[c][(cby+dy)*nw+(cbx+dx)] = avgNZ
						}
					}
				}
				if nz == 0 {
					continue
				}
				baseCtx := bCtx*458 + 37*nbBlockCtx + presetOffset
				remNZ := nz
				prev := 1
				if remNZ > size>>4 {
					prev = 0
				}
				if numBlocks == 1 {
					for k := 1; k < 64 && remNZ > 0; k++ {
						cCtx := (coeffNumNonzeroContext[remNZ]+coeffFreqContext[k])*2 + prev + baseCtx
						v := qArr[order[k]]
						if v != 0 {
							tokens = append(tokens, entropyToken{ctx: uint16(cCtx), val: packSigned(v)})
							remNZ--
							prev = 1
						} else {
							tokens = append(tokens, entropyToken{ctx: uint16(cCtx), val: 0})
							prev = 0
						}
					}
				} else {
					for k := numBlocks; k < size && remNZ > 0; k++ {
						nzIdx := (remNZ + nbMask) >> nbShift
						kIdx := k >> nbShift
						cCtx := (coeffNumNonzeroContext[nzIdx]+coeffFreqContext[kIdx])*2 + prev + baseCtx
						v := qArr[order[k]]
						if v != 0 {
							tokens = append(tokens, entropyToken{ctx: uint16(cCtx), val: packSigned(v)})
							remNZ--
							prev = 1
						} else {
							tokens = append(tokens, entropyToken{ctx: uint16(cCtx), val: 0})
							prev = 0
						}
					}
				}
			}
		}
	}
	return tokens
}

// splitVarDCTPasses 按多Pass移位与下采样配置将VarDCT块量化系数拆分为各渐进Pass的残差系数
// 入参: vd VarDCT帧数据结构, passes 多Pass渐进配置
// 返回: [][3][][]int32 按Pass索引与通道组织的量化系数切片
func splitVarDCTPasses(vd *vardctFrameData, passes PassesInfo) [][3][][]int32 {
	np := int(passes.NumPasses)
	if np <= 1 {
		return [][3][][]int32{vd.blockCoeffs}
	}
	res := make([][3][][]int32, np)
	for p := range np {
		for c := range 3 {
			res[p][c] = make([][]int32, len(vd.blockCoeffs[c]))
		}
	}
	passDS := make([]uint32, np)
	for p := range np {
		passDS[p] = 1
	}
	if len(passes.Downsample) > 0 && len(passes.LastPass) > 0 {
		nDS := min(len(passes.Downsample), len(passes.LastPass))
		prevLP := -1
		for i := range nDS {
			ds := passes.Downsample[i]
			lp := int(passes.LastPass[i])
			if ds <= 1 || lp >= np-1 || lp <= prevLP {
				continue
			}
			for p := prevLP + 1; p <= lp; p++ {
				passDS[p] = ds
			}
			prevLP = lp
		}
	}
	var remBuf []int32
	for c := range 3 {
		for idx, qArr := range vd.blockCoeffs[c] {
			if qArr == nil {
				continue
			}
			if cap(remBuf) < len(qArr) {
				remBuf = make([]int32, len(qArr))
			}
			rem := remBuf[:len(qArr)]
			copy(rem, qArr)
			dt := uint8(dct8x8)
			if !vd.anySub {
				dt = vd.blockMeta[idx].dctType
			}
			info := dctTypes[dt]
			cCols, cRows := info.coeffCols, info.coeffRows
			for p := range np {
				var sh uint
				if p < np-1 && p < len(passes.Shift) {
					sh = uint(passes.Shift[p])
				}
				ds := int(passDS[p])
				var out []int32
				if ds > 1 {
					lfCols := max(1, cCols/ds)
					lfRows := max(1, cRows/ds)
					for y := range lfRows {
						rOff := y * cCols
						for x := range lfCols {
							pos := rOff + x
							if v := rem[pos]; v != 0 {
								part := v
								if sh > 0 {
									part = v / int32(1<<sh)
								}
								if part != 0 {
									if out == nil {
										out = make([]int32, len(qArr))
									}
									out[pos] = part
									rem[pos] -= part << sh
								}
							}
						}
					}
				} else {
					for i, v := range rem {
						if v == 0 {
							continue
						}
						part := v
						if sh > 0 {
							part = v / int32(1<<sh)
						}
						if part != 0 {
							if out == nil {
								out = make([]int32, len(qArr))
							}
							out[i] = part
							rem[i] -= part << sh
						}
					}
				}
				if out != nil {
					res[p][c][idx] = out
				}
			}
		}
	}
	return res
}

// safeExtraModularPredictor 根据码流头扩展通道位深选择不会引发高位溢出分叉的安全Modular预测器
// 入参: hdr 码流头配置
// 返回: uint8 安全Modular预测器编号（0或5）
func safeExtraModularPredictor(hdr *codestreamHeader) uint8 {
	for _, ec := range hdr.extraChannels {
		if ec.BitDepth.FloatSample || ec.BitDepth.BitsPerSample >= 31 {
			return 0
		}
	}
	return 5
}

// encodeVarDCTLFGroupStream 编码单个VarDCT低频组的直流通道、低频扩展通道与高频块元数据流
// 入参: bw 位流写入器, vd VarDCT帧数据结构, fh 当前帧头, hdr 码流头配置, lfGroupIdx 当前低频组索引, extraChans 待随帧编码的扩展Modular通道列表, extraQuant 各扩展通道量化步长
// 返回: error 编码错误
func encodeVarDCTLFGroupStream(bw *bitWriter, vd *vardctFrameData, fh *frameHeader, hdr *codestreamHeader, lfGroupIdx int, extraChans []modularChannel, extraQuant []int32) error {
	codedW, codedH := fh.codedSize()
	lfgd := fh.groupDim() * 8
	lfx := (codedW + lfgd - 1) / lfgd
	gx := lfGroupIdx % lfx
	gy := lfGroupIdx / lfx
	x0 := gx * lfgd
	y0 := gy * lfgd
	lfw := min(lfgd, codedW-x0)
	lfh := min(lfgd, codedH-y0)
	bx0 := x0 / 8
	by0 := y0 / 8
	maxHS := max(vd.chanHShift[0], max(vd.chanHShift[1], vd.chanHShift[2]))
	maxVS := max(vd.chanVShift[0], max(vd.chanVShift[1], vd.chanVShift[2]))
	lfbw := (lfw + 7) / 8
	lfbh := (lfh + 7) / 8
	if vd.anySub {
		lfbw = ((lfbw + (1 << maxHS) - 1) >> maxHS) << maxHS
		lfbh = ((lfbh + (1 << maxVS) - 1) >> maxVS) << maxVS
	}
	if fh.flags&FlagUseLFFrame == 0 {
		bw.writeBits(uint64(vd.lfExtraPrec&3), 2)
		modOrder := [3]int{1, 0, 2}
		dcChans := make([]modularChannel, 3)
		for k := range 3 {
			c := modOrder[k]
			cw := lfbw >> vd.chanHShift[c]
			ch := lfbh >> vd.chanVShift[c]
			data := make([]int32, cw*ch)
			srcW := vd.lfBlocksW[c]
			cbx0 := bx0 >> vd.chanHShift[c]
			cby0 := by0 >> vd.chanVShift[c]
			for y := range ch {
				for x := range cw {
					data[y*cw+x] = vd.lfQuant[c][(cby0+y)*srcW+(cbx0+x)]
				}
			}
			dcChans[k] = modularChannel{w: cw, h: ch, data: data}
		}
		if err := encodeModularSubstream(bw, dcChans, false, 5, true); err != nil {
			return err
		}
	}
	if len(extraChans) > 0 {
		var lfSub []modularChannel
		var lfQ []int32
		for ci, ch := range extraChans {
			if ch.hshift < 3 || ch.vshift < 3 || ch.hshift > 30 || ch.vshift > 30 {
				continue
			}
			if (lfgd>>ch.hshift) <= 0 || (lfgd>>ch.vshift) <= 0 {
				continue
			}
			cx := x0 >> ch.hshift
			cy := y0 >> ch.vshift
			cw := min((lfw+(1<<ch.hshift)-1)>>ch.hshift, ch.w-cx)
			chh := min((lfh+(1<<ch.vshift)-1)>>ch.vshift, ch.h-cy)
			if cw <= 0 || chh <= 0 {
				continue
			}
			d := make([]int32, cw*chh)
			for ry := range chh {
				copy(d[ry*cw:(ry+1)*cw], ch.data[(cy+ry)*ch.w+cx:(cy+ry)*ch.w+cx+cw])
			}
			lfSub = append(lfSub, modularChannel{w: cw, h: chh, hshift: ch.hshift, vshift: ch.vshift, data: d})
			if ci < len(extraQuant) {
				lfQ = append(lfQ, extraQuant[ci])
			} else {
				lfQ = append(lfQ, 1)
			}
		}
		if len(lfSub) > 0 {
			if err := encodeModularSubstreamEx(bw, lfSub, modularEncodeConfig{predictor: safeExtraModularPredictor(hdr), quantSteps: lfQ, useANS: true}); err != nil {
				return err
			}
		}
	}
	bwRaw := lfbw
	bhRaw := lfbh
	var dctList []int32
	var mulList []int32
	for y := range bhRaw {
		for x := range bwRaw {
			meta := vd.blockMeta[(by0+y)*vd.blocksW+(bx0+x)]
			if meta.isStart {
				dctList = append(dctList, int32(meta.dctType))
				mulList = append(mulList, meta.hfMul-1)
			}
		}
	}
	nbBlocks := len(dctList)
	nbBits := int(ceilLog2(uint32(bwRaw * bhRaw)))
	bw.writeBits(uint64(nbBlocks-1), nbBits)
	cw64 := (bwRaw + 7) / 8
	ch64 := (bhRaw + 7) / 8
	cx0 := x0 / 64
	cy0 := y0 / 64
	xFromY := make([]int32, cw64*ch64)
	bFromY := make([]int32, cw64*ch64)
	for y := range ch64 {
		for x := range cw64 {
			si := (cy0+y)*vd.corrW + (cx0 + x)
			xFromY[y*cw64+x] = vd.xFromY[si]
			bFromY[y*cw64+x] = vd.bFromY[si]
		}
	}
	blkInfo := make([]int32, nbBlocks*2)
	copy(blkInfo[:nbBlocks], dctList)
	copy(blkInfo[nbBlocks:], mulList)
	sharp := make([]int32, bwRaw*bhRaw)
	for y := range bhRaw {
		for x := range bwRaw {
			sharp[y*bwRaw+x] = vd.sharpness[(by0+y)*vd.blocksW+(bx0+x)]
		}
	}
	hfChans := []modularChannel{
		{w: cw64, h: ch64, hshift: 3, vshift: 3, data: xFromY},
		{w: cw64, h: ch64, hshift: 3, vshift: 3, data: bFromY},
		{w: nbBlocks, h: 2, data: blkInfo},
		{w: bwRaw, h: bhRaw, data: sharp},
	}
	return encodeModularSubstream(bw, hfChans, false, 0, true)
}

// encodeVarDCTCore 将已量化的VarDCT帧数据、特征与扩展通道编码为帧TOC所需的全部分段字节切片
// 入参: ctx 控制取消的Context, fh 当前帧头, hdr 码流头, vd 已填充量化系数的VarDCT帧数据, lfDef 低频反量化乘数是否采用默认值, corrDef 通道相关性是否采用默认值, raw8 可选自定义8x8反量化矩阵, extraChans 扩展Modular通道列表, extraQuant 扩展通道量化步长列表, feat 帧全局特征配置, workers 并发工作Goroutine数量, effort 编码努力等级
// 返回: [][]byte 按JXL分段顺序排列的字节切片列表, error 编码或取消错误
func encodeVarDCTCore(
	ctx context.Context,
	fh *frameHeader,
	hdr *codestreamHeader,
	vd *vardctFrameData,
	lfDef bool,
	corrDef bool,
	raw8 *rawDequant8x8,
	extraChans []modularChannel,
	extraQuant []int32,
	feat *frameFeaturesEncode,
	workers int,
	effort int,
) ([][]byte, error) {
	return encodeVarDCTCoreEx(ctx, fh, hdr, vd, lfDef, corrDef, raw8, extraChans, extraQuant, feat, workers, effort, 0)
}

// encodeVarDCTCoreEx 按指定解码速度档位将已量化的VarDCT帧数据、特征与扩展通道编码为帧TOC全部分段
// 入参: ctx 控制取消的Context, fh 当前帧头, hdr 码流头, vd 已填充量化系数的VarDCT帧数据, lfDef 低频反量化乘数是否采用默认值, corrDef 通道相关性是否采用默认值, raw8 可选自定义8x8反量化矩阵, extraChans 扩展Modular通道列表, extraQuant 扩展通道量化步长列表, feat 帧全局特征配置, workers 并发工作Goroutine数量, effort 编码努力等级, decodingSpeed 解码速度档位（0至4）
// 返回: [][]byte 按JXL分段顺序排列的字节切片列表, error 编码或取消错误
func encodeVarDCTCoreEx(
	ctx context.Context,
	fh *frameHeader,
	hdr *codestreamHeader,
	vd *vardctFrameData,
	lfDef bool,
	corrDef bool,
	raw8 *rawDequant8x8,
	extraChans []modularChannel,
	extraQuant []int32,
	feat *frameFeaturesEncode,
	workers int,
	effort int,
	decodingSpeed int,
) ([][]byte, error) {
	numGroups, numLFGroups, numSections := fh.groupCounts()
	codedW, codedH := fh.codedSize()
	gd := fh.groupDim()
	gxCount := (codedW + gd - 1) / gd
	np := int(fh.passes.NumPasses)
	if np < 1 {
		np = 1
	}
	maxClusters := 40
	switch {
	case decodingSpeed >= 4:
		maxClusters = 8
	case decodingSpeed >= 3:
		maxClusters = 16
	case decodingSpeed >= 1:
		maxClusters = 24
	}
	orderEffort := effort
	if decodingSpeed >= 4 || effort <= 2 {
		orderEffort = 1
	}
	useANS := effort >= 3
	passData := splitVarDCTPasses(vd, fh.passes)
	numPresets := 1
	groupPreset := make([]int, numGroups)
	if numSections > 1 && numGroups >= 4 && effort >= 7 && decodingSpeed < 2 {
		nbBlockCtx := vd.bctx.numBlockCtx
		maxP := min(min(numGroups/2, 4), 65535/(495*nbBlockCtx))
		if maxP > 1 {
			type grpScore struct {
				g   int
				den float64
			}
			scores := make([]grpScore, numGroups)
			for g := range numGroups {
				gx := g % gxCount
				gy := g / gxCount
				x0, y0 := gx*gd, gy*gd
				gw, gh := min(gd, codedW-x0), min(gd, codedH-y0)
				bx0, by0 := x0/8, y0/8
				gbw, gbh := (gw+7)/8, (gh+7)/8
				nzCnt := 0
				yHS, yVS := vd.chanHShift[1], vd.chanVShift[1]
				yW, yH := vd.lfBlocksW[1], vd.lfBlocksH[1]
				for by := range gbh {
					gby := by0 + by
					if (gby & ((1 << yVS) - 1)) != 0 {
						continue
					}
					cy := gby >> yVS
					if cy >= yH {
						continue
					}
					for bx := range gbw {
						gbx := bx0 + bx
						if (gbx & ((1 << yHS) - 1)) != 0 {
							continue
						}
						cx := gbx >> yHS
						if cx >= yW {
							continue
						}
						bi := gby*vd.blocksW + gbx
						if !vd.blockMeta[bi].isStart {
							continue
						}
						cbi := cy*yW + cx
						if cbi < len(vd.blockCoeffs[1]) {
							if qArr := vd.blockCoeffs[1][cbi]; qArr != nil {
								for k := 1; k < len(qArr); k++ {
									if qArr[k] != 0 {
										nzCnt++
									}
								}
							}
						}
					}
				}
				scores[g] = grpScore{g: g, den: float64(nzCnt) / float64(max(1, gbw*gbh))}
			}
			sort.Slice(scores, func(i, j int) bool {
				if scores[i].den != scores[j].den {
					return scores[i].den < scores[j].den
				}
				return scores[i].g < scores[j].g
			})
			if scores[numGroups-1].den > scores[0].den*1.5+1.0 {
				numPresets = maxP
				for rank, sc := range scores {
					pIdx := rank * numPresets / numGroups
					if pIdx >= numPresets {
						pIdx = numPresets - 1
					}
					groupPreset[sc.g] = pIdx
				}
			}
		}
	}
	presetStride := 495 * vd.bctx.numBlockCtx
	passUsedOrders := make([]uint32, np)
	passOrders := make([][13][3][]uint32, np)
	passPerms := make([][13][3][]int, np)
	passTokens := make([][][]entropyToken, np)
	passTokBufs := make([][]*modTokenBuf, np)
	defer func() {
		for p := range passTokBufs {
			for g := range passTokBufs[p] {
				putModTokenBuf(passTokBufs[p][g])
			}
		}
	}()
	estGroupTok := max(256, min(65536, ((min(gd, codedW)+7)/8)*((min(gd, codedH)+7)/8)*48))
	for p := range np {
		passUsedOrders[p], passOrders[p], passPerms[p] = buildPassOrders(vd, passData[p], orderEffort)
		passTokens[p] = make([][]entropyToken, numGroups)
		passTokBufs[p] = make([]*modTokenBuf, numGroups)
		if err := runWorkers(ctx, workers, numGroups, func(_ context.Context, g int) error {
			tb := getModTokenBuf(estGroupTok)
			toks := collectPassGroupTokens(vd, fh, g, passData[p], &passOrders[p], groupPreset[g]*presetStride, tb.data[:0])
			tb.data = toks
			passTokBufs[p][g] = tb
			passTokens[p][g] = toks
			return nil
		}); err != nil {
			return nil, err
		}
	}
	globalExtraCount := 0
	if numSections == 1 {
		globalExtraCount = len(extraChans)
	} else {
		for _, ch := range extraChans {
			if ch.w > gd || ch.h > gd {
				break
			}
			globalExtraCount++
		}
	}
	globalExtra := extraChans[:globalExtraCount]
	remExtra := extraChans[globalExtraCount:]
	var globalQuant, remQuant []int32
	if len(extraQuant) >= globalExtraCount {
		globalQuant = extraQuant[:globalExtraCount]
		remQuant = extraQuant[globalExtraCount:]
	} else if len(extraQuant) > 0 {
		globalQuant = extraQuant
	}
	baseClusters := buildHFPassClusterMap(numPresets, vd.bctx.numBlockCtx)
	numDist := len(baseClusters)
	defaultHFCfg := hybridUintConfig{splitExponent: 4, split: 16, msbInToken: 1, lsbInToken: 0}
	writeUsedOrders := func(bw *bitWriter, usedOrders uint32, perms *[13][3][]int) error {
		if err := bw.writeU32(usedOrders, 0x5f, 0, 0x13, 0, 0x00, 0, 0, 13); err != nil {
			return err
		}
		if usedOrders == 0 {
			return nil
		}
		var pToks []entropyToken
		for b := range 13 {
			if usedOrders&(1<<b) == 0 {
				continue
			}
			sz := orderIDDims[b][0] * orderIDDims[b][1]
			skip := sz / 64
			for c := range 3 {
				pToks = append(pToks, encodePermutationTokens(perms[b][c], skip)...)
			}
		}
		encodeEntropyStreamPrefix(bw, 8, pToks, []uint8{0, 1, 2, 3, 4, 5, 6, 7}, nil)
		return nil
	}
	if numSections == 1 {
		bw := newBitWriter(codedW * codedH)
		if err := writeFrameGlobalFeatures(bw, fh, hdr, feat, float64(vd.corr.baseCorrX), float64(vd.corr.baseCorrB)); err != nil {
			return nil, err
		}
		if err := writeLFChannelDequant(bw, vd.lfDequant, lfDef); err != nil {
			return nil, err
		}
		if err := writeQuantizer(bw, vd.quantizer); err != nil {
			return nil, err
		}
		bw.writeBool(true)
		if err := writeLFChannelCorr(bw, vd.corr, corrDef); err != nil {
			return nil, err
		}
		bw.writeBool(false)
		if len(globalExtra) > 0 {
			if err := encodeModularSubstreamEx(bw, globalExtra, modularEncodeConfig{predictor: safeExtraModularPredictor(hdr), quantSteps: globalQuant, useANS: useANS, workers: workers}); err != nil {
				return nil, err
			}
		}
		if err := encodeVarDCTLFGroupStream(bw, vd, fh, hdr, 0, nil, nil); err != nil {
			return nil, err
		}
		if err := writeDequantMatrices(bw, raw8); err != nil {
			return nil, err
		}
		if err := writeUsedOrders(bw, passUsedOrders[0], &passPerms[0]); err != nil {
			return nil, err
		}
		var cl []uint8
		if effort >= 5 {
			cl, _ = clusterHistograms(baseClusters, passTokens[0], defaultHFCfg, maxClusters)
		} else {
			cl, _ = remapActiveClusters(baseClusters, passTokens[0])
		}
		if effort >= 7 && decodingSpeed < 3 && len(passTokens[0][0]) >= 256 {
			ansBW := newBitWriter(len(passTokens[0][0]))
			ee, err := buildAndWriteEntropyEncoder(ansBW, numDist, cl, passTokens[0], nil, useANS)
			if err != nil {
				return nil, err
			}
			ee.encodeStream(ansBW, passTokens[0][0])
			ee.release()
			lzBW := newBitWriter(len(passTokens[0][0]))
			if err := encodeEntropyStreamLZ77(lzBW, numDist, passTokens[0][0], cl, nil, 0, useANS); err != nil {
				return nil, err
			}
			if len(lzBW.data)*8+lzBW.bits < len(ansBW.data)*8+ansBW.bits {
				bw.appendBitWriter(lzBW)
			} else {
				bw.appendBitWriter(ansBW)
			}
		} else {
			ee, err := buildAndWriteEntropyEncoder(bw, numDist, cl, passTokens[0], nil, useANS)
			if err != nil {
				return nil, err
			}
			ee.encodeStream(bw, passTokens[0][0])
			ee.release()
		}
		return [][]byte{bw.bytes()}, nil
	}
	sections := make([][]byte, numSections)
	lfgBW := newBitWriter(256)
	if err := writeFrameGlobalFeatures(lfgBW, fh, hdr, feat, float64(vd.corr.baseCorrX), float64(vd.corr.baseCorrB)); err != nil {
		return nil, err
	}
	if err := writeLFChannelDequant(lfgBW, vd.lfDequant, lfDef); err != nil {
		return nil, err
	}
	if err := writeQuantizer(lfgBW, vd.quantizer); err != nil {
		return nil, err
	}
	lfgBW.writeBool(true)
	if err := writeLFChannelCorr(lfgBW, vd.corr, corrDef); err != nil {
		return nil, err
	}
	lfgBW.writeBool(false)
	if len(globalExtra) > 0 {
		if err := encodeModularSubstreamEx(lfgBW, globalExtra, modularEncodeConfig{predictor: safeExtraModularPredictor(hdr), quantSteps: globalQuant, useANS: useANS, workers: workers}); err != nil {
			return nil, err
		}
	} else if len(extraChans) > 0 {
		lfgBW.writeBool(false)
		lfgBW.writeBool(true)
		if err := lfgBW.writeU32(0, 0, 0, 1, 0, 2, 4, 18, 8); err != nil {
			return nil, err
		}
	}
	sections[0] = lfgBW.bytes()
	if err := runWorkers(ctx, workers, numLFGroups, func(_ context.Context, lfg int) error {
		bw := newBitWriter(1024)
		if err := encodeVarDCTLFGroupStream(bw, vd, fh, hdr, lfg, remExtra, remQuant); err != nil {
			return err
		}
		sections[1+lfg] = bw.bytes()
		return nil
	}); err != nil {
		return nil, err
	}
	hfGlobalBW := newBitWriter(4096)
	if err := writeDequantMatrices(hfGlobalBW, raw8); err != nil {
		return nil, err
	}
	npBits := int(ceilLog2(uint32(numGroups)))
	hfGlobalBW.writeBits(uint64(numPresets-1), npBits)
	hfpBits := int(ceilLog2(uint32(numPresets)))
	encoders := make([]*entropyEncoder, np)
	passLZSyms := make([]*rawEncSymStreams, np)
	defer func() {
		for _, ee := range encoders {
			ee.release()
		}
		for _, ls := range passLZSyms {
			ls.release()
		}
	}()
	useMultiLZ77 := effort >= 8 && decodingSpeed < 3
	for p := range np {
		if err := writeUsedOrders(hfGlobalBW, passUsedOrders[p], &passPerms[p]); err != nil {
			return nil, err
		}
		var cl []uint8
		if effort >= 5 {
			cl, _ = clusterHistograms(baseClusters, passTokens[p], defaultHFCfg, maxClusters)
		} else {
			cl, _ = remapActiveClusters(baseClusters, passTokens[p])
		}
		ee, lzSyms, err := buildAndWriteEntropyEncoderWithLZ77(hfGlobalBW, numDist, cl, passTokens[p], nil, nil, useANS, useMultiLZ77)
		if err != nil {
			return nil, err
		}
		encoders[p] = ee
		passLZSyms[p] = lzSyms
	}
	sections[1+numLFGroups] = hfGlobalBW.bytes()
	for p := range np {
		passBase := 2 + numLFGroups + p*numGroups
		ee := encoders[p]
		lzSyms := passLZSyms[p]
		minShift, maxShift := passShiftRange(fh.passes, p)
		hasExtraPass := len(remExtra) > 0 && minShift < maxShift
		if err := runWorkers(ctx, workers, numGroups, func(_ context.Context, g int) error {
			gbw := newBitWriter(2048)
			if hfpBits > 0 {
				gbw.writeBits(uint64(groupPreset[g]), hfpBits)
			}
			if lzSyms != nil {
				ee.encodeRawSyms(gbw, lzSyms.streams[g])
			} else {
				ee.encodeStream(gbw, passTokens[p][g])
			}
			if hasExtraPass {
				gx := g % gxCount
				gy := g / gxCount
				x0 := gx * gd
				y0 := gy * gd
				gw := min(gd, codedW-x0)
				gh := min(gd, codedH-y0)
				var sub []modularChannel
				var subQ []int32
				for ci, ch := range remExtra {
					if ch.hshift > 30 || ch.vshift > 30 || (ch.hshift >= 3 && ch.vshift >= 3) {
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
					d := make([]int32, cw*chh)
					for ry := range chh {
						copy(d[ry*cw:(ry+1)*cw], ch.data[(cy+ry)*ch.w+cx:(cy+ry)*ch.w+cx+cw])
					}
					sub = append(sub, modularChannel{w: cw, h: chh, hshift: ch.hshift, vshift: ch.vshift, data: d})
					if ci < len(remQuant) {
						subQ = append(subQ, remQuant[ci])
					} else {
						subQ = append(subQ, 1)
					}
				}
				if len(sub) > 0 {
					subWorkers := workers
					if resolveWorkers(workers, numGroups) > 1 {
						subWorkers = 1
					}
					if err := encodeModularSubstreamEx(gbw, sub, modularEncodeConfig{predictor: safeExtraModularPredictor(hdr), quantSteps: subQ, useANS: true, workers: subWorkers}); err != nil {
						return err
					}
				}
			}
			sections[passBase+g] = gbw.bytes()
			return nil
		}); err != nil {
			return nil, err
		}
	}
	return sections, nil
}

// encodeVarDCTFrameData 对输入光栅执行XYB转换、块划分、正向变换、CfL估计、量化与VarDCT分段编码
// 入参: ctx 控制取消的Context, raster 输入光栅图像, hdr 码流头, fh 当前帧头, opts 编码选项, feat 帧全局特征配置
// 返回: [][]byte 编码生成的帧分段字节列表, *vardctFrameData 编码过程中的VarDCT帧数据, error 编码错误
func encodeVarDCTFrameData(ctx context.Context, raster *Raster, hdr *codestreamHeader, fh *frameHeader, opts EncodeOptions, feat *frameFeaturesEncode) ([][]byte, *vardctFrameData, error) {
	return encodeVarDCTFrameDataEx(ctx, raster, hdr, fh, opts, feat, nil, false, nil)
}

// encodeVarDCTFrameDataEx 支持外部闭环LF回调、原始扩展通道源与强制8x8模式的VarDCT帧核心编码管线
// 入参: ctx 控制取消的Context, raster 输入光栅图像, hdr 码流头, fh 当前帧头, opts 编码选项, feat 帧全局特征配置, rawExtraSrc 可选原始全分辨率扩展通道源（用于LF帧避免双重下采样）, force8x8 是否强制仅使用8x8块且保留高频尾系数, resolveLF 可选闭环LF帧编码回调（接收本帧原始LF平面并返回解码端重建LF平面）
// 返回: [][]byte 编码生成的帧分段字节列表, *vardctFrameData 编码过程中的VarDCT帧数据, error 编码错误
func encodeVarDCTFrameDataEx(
	ctx context.Context,
	raster *Raster,
	hdr *codestreamHeader,
	fh *frameHeader,
	opts EncodeOptions,
	feat *frameFeaturesEncode,
	rawExtraSrc *Raster,
	force8x8 bool,
	resolveLF func(lfRaw [3][]float64, lfW, lfH int) ([3][]float64, error),
) ([][]byte, *vardctFrameData, error) {
	colorRaster := raster
	if fh.upsampling > 1 && !opts.AlreadyDownsampled {
		colorRaster = downsampleRasterColor(raster, int(fh.upsampling))
	}
	w, h := colorRaster.Width, colorRaster.Height
	bw := (w + 7) / 8
	bh := (h + 7) / 8
	padW := bw * 8
	padH := bh * 8
	dist := distanceFromOptions(opts)
	if dist < 0.01 {
		dist = 0.01
	}
	effort := opts.Effort
	if effort <= 0 {
		effort = 7
	}
	ds := max(0, min(4, opts.DecodingSpeed))
	oim := roundtripOpsinMatrixF16(hdr.opsinMatrix)
	var srcPoolBufs [3]*float32Buf
	var srcP [3][]float32
	directPadded := w == padW && h == padH
	hasSub := fh.jpegUpsampling[0] != 0 || fh.jpegUpsampling[1] != 0 || fh.jpegUpsampling[2] != 0
	srcAllocLen := w * h
	if !hasSub {
		srcAllocLen = padW * padH
	}
	if fh.doYCbCr {
		rP := colorRaster.Planes[0]
		gP, bP := rP, rP
		if colorRaster.ColorChannels >= 3 {
			gP, bP = colorRaster.Planes[1], colorRaster.Planes[2]
		}
		srcP[0], srcP[1], srcP[2] = rgbToYCbCrWorkers(rP, gP, bP, opts.Workers)
	} else if fh.frameType == FrameLF {
		for c := range 3 {
			srcPoolBufs[c] = getFilterBuf(srcAllocLen)
			copy(srcPoolBufs[c].data[:w*h], colorRaster.Planes[c][:w*h])
			srcP[c] = srcPoolBufs[c].data
		}
	} else if !hdr.xybEncoded {
		rP := colorRaster.Planes[0]
		gP, bP := rP, rP
		if colorRaster.ColorChannels >= 3 {
			gP, bP = colorRaster.Planes[1], colorRaster.Planes[2]
		}
		srcPlanes := [3][]float32{rP, gP, bP}
		for c := range 3 {
			srcPoolBufs[c] = getFilterBuf(srcAllocLen)
			copy(srcPoolBufs[c].data[:w*h], srcPlanes[c][:w*h])
			srcP[c] = srcPoolBufs[c].data
		}
	} else {
		for c := range 3 {
			srcPoolBufs[c] = getFilterBuf(srcAllocLen)
			srcP[c] = srcPoolBufs[c].data
		}
		rasterToXYBIntoBufs(colorRaster, hdr.colorEncoding, hdr.iccProfile, oim, hdr.toneMapping.IntensityTarget, opts.Workers, srcP)
	}
	releaseSrcPool := func() {
		for c := range 3 {
			if srcPoolBufs[c] != nil {
				putFilterBuf(srcPoolBufs[c])
				srcPoolBufs[c] = nil
			}
		}
	}
	defer releaseSrcPool()
	targetQ := 0.85 / dist
	baseHFMul := int32(16)
	if dist < 0.25 {
		baseHFMul = 32
	} else if dist > 3.0 {
		baseHFMul = 8
	}
	gsFloat := math.Round(65536.0 * targetQ / float64(baseHFMul))
	for gsFloat > 73728 && baseHFMul < 256 {
		baseHFMul = min(int32(256), baseHFMul*2)
		gsFloat = math.Round(65536.0 * targetQ / float64(baseHFMul))
	}
	if gsFloat < 1 {
		gsFloat = 1
	}
	if gsFloat > 73728 {
		gsFloat = 73728
	}
	gs := uint32(gsFloat)
	qlfFloat := math.Round(65536.0 / (float64(gs) * math.Max(0.05, dist)))
	if qlfFloat < 1 {
		qlfFloat = 1
	}
	if qlfFloat > 65536 {
		qlfFloat = 65536
	}
	qlf := uint32(qlfFloat)
	lfDequant := [3]float32{1.0 / 4096.0, 1.0 / 512.0, 1.0 / 256.0}
	corr := lfChannelCorr{colourFactor: 84, baseCorrX: 0.0, baseCorrB: 1.0, xFactorLF: 128, bFactorLF: 128}
	lfDef, corrDef := true, true
	if fh.doYCbCr || !hdr.xybEncoded {
		lfDequant = [3]float32{1.0 / 512.0, 1.0 / 512.0, 1.0 / 512.0}
		corr.baseCorrB = 0.0
		lfDef, corrDef = false, false
	}
	q := vardctQuantizer{globalScale: gs, quantLF: qlf}
	bctx := blockCtxMap{ctxMap: defaultBlockCtxMapValues, numBlockCtx: 15}
	vd := initVarDCTFrameData(fh, lfDequant, q, bctx, corr)
	vd.ensureBlockCoeffs()
	dm := &dequantMatrices{}
	var raw8 *rawDequant8x8
	if fh.doYCbCr || !hdr.xybEncoded {
		raw8 = &rawDequant8x8{denom: f16ToF32(0x1004)}
		raw8.mats[1] = [64]int32{
			16, 11, 10, 16, 24, 40, 51, 61,
			12, 12, 14, 19, 26, 58, 60, 55,
			14, 13, 16, 24, 40, 57, 69, 56,
			14, 17, 22, 29, 51, 87, 80, 62,
			18, 22, 37, 56, 68, 109, 103, 77,
			24, 35, 55, 64, 81, 104, 113, 92,
			49, 64, 78, 87, 103, 121, 120, 101,
			72, 92, 95, 98, 112, 100, 103, 99,
		}
		cBase := raw8.mats[1]
		if fh.doYCbCr {
			cBase = [64]int32{
				17, 18, 24, 47, 99, 99, 99, 99,
				18, 21, 26, 66, 99, 99, 99, 99,
				24, 26, 56, 99, 99, 99, 99, 99,
				47, 66, 99, 99, 99, 99, 99, 99,
				99, 99, 99, 99, 99, 99, 99, 99,
				99, 99, 99, 99, 99, 99, 99, 99,
				99, 99, 99, 99, 99, 99, 99, 99,
				99, 99, 99, 99, 99, 99, 99, 99,
			}
		}
		raw8.mats[0] = cBase
		raw8.mats[2] = cBase
		for c := range 3 {
			dm.mats[dctTypes[dct8x8].quantIdx][c] = make([]float64, 64)
			for pos := range 64 {
				dm.mats[dctTypes[dct8x8].quantIdx][c][pos] = float64(raw8.mats[c][pos]) * float64(raw8.denom)
			}
		}
	}
	vd.dequant = dm
	invScale := 65536.0 / (float64(q.globalScale) * float64(q.quantLF))
	mDC := [3]float64{
		float64(lfDequant[0]) * invScale,
		float64(lfDequant[1]) * invScale,
		float64(lfDequant[2]) * invScale,
	}
	invGS := 65536.0 / float64(q.globalScale)
	gsDiv65536 := float64(q.globalScale) * (1.0 / 65536.0)
	qmScale := [3]float64{1.0, 1.0, 1.0}
	if hdr.xybEncoded {
		qmScale[0] = math.Pow(0.8, float64(int(fh.xQMScale)-2))
		qmScale[2] = math.Pow(0.8, float64(int(fh.bQMScale)-2))
	}
	invQMScale := [3]float64{1.0 / qmScale[0], 1.0 / qmScale[1], 1.0 / qmScale[2]}
	qbn := float64(oim.QuantBiasNumerator)
	qbn32 := oim.QuantBiasNumerator
	biasLUT32, biasLUT64 := buildVarDCTBiasLUT(oim)
	var invHFMulLUT [257]float64
	for m := 1; m <= 256; m++ {
		invHFMulLUT[m] = invGS / float64(m)
	}
	if vd.anySub {
		if fh.restoration.Gaborish {
			applyInverseGaborishWorkers(srcP, w, h, fh.restoration, opts.Workers)
		}
		yPadW := vd.blocksW * 8
		yPadH := vd.blocksH * 8
		yPadBuf := getFilterBuf(yPadW * yPadH)
		defer putFilterBuf(yPadBuf)
		yPad := yPadBuf.data
		for y := range yPadH {
			sy := min(y, h-1)
			sRow := srcP[1][sy*w : (sy+1)*w]
			dRow := yPad[y*yPadW : (y+1)*yPadW]
			copy(dRow[:w], sRow)
			last := sRow[w-1]
			for x := w; x < yPadW; x++ {
				dRow[x] = last
			}
		}
		if err := runBandWorkers(ctx, opts.Workers, vd.blocksH, 4, func(by0, by1 int) {
			for by := by0; by < by1; by++ {
				for bx := range vd.blocksW {
					gi := by*vd.blocksW + bx
					v8 := blockRectVariance(yPad, yPadW, bx*8, by*8, 8, 8)
					hfG, pkG, yM := computeBlockMasking(yPad, yPadW, bx*8, by*8, 8, 8)
					mul, sh := computeAdaptiveQuantAndSharp(baseHFMul, v8, hfG, pkG, yM, dct8x8, true)
					vd.blockMeta[gi] = vardctBlockMeta{dctType: dct8x8, hfMul: mul, isStart: true}
					vd.sharpness[gi] = sh
				}
			}
		}); err != nil {
			vd.release()
			return nil, nil, err
		}
		ord8 := naturalCoeffOrder(0)
		var subAlloc vardctInt32SlabAlloc
		for c := range 3 {
			sh := 1 << vd.chanHShift[c]
			sv := 1 << vd.chanVShift[c]
			cw := (w + sh - 1) / sh
			ch := (h + sv - 1) / sv
			sub := srcP[c]
			var subBuf *float32Buf
			if sh > 1 || sv > 1 {
				subBuf = getFilterBuf(cw * ch)
				sub = subBuf.data
				for y := range ch {
					sy0 := y * sv
					sy1 := min(sy0+sv, h)
					for x := range cw {
						sx0 := x * sh
						sx1 := min(sx0+sh, w)
						var sum float64
						for sy := sy0; sy < sy1; sy++ {
							for sx := sx0; sx < sx1; sx++ {
								sum += float64(srcP[c][sy*w+sx])
							}
						}
						sub[y*cw+x] = float32(sum / float64((sy1-sy0)*(sx1-sx0)))
					}
				}
			}
			cbw, cbh := vd.lfBlocksW[c], vd.lfBlocksH[c]
			cpw, cph := cbw*8, cbh*8
			cpadBuf := getFilterBuf(cpw * cph)
			cpad := cpadBuf.data
			for y := range cph {
				sy := min(y, ch-1)
				sRow := sub[sy*cw : (sy+1)*cw]
				dRow := cpad[y*cpw : (y+1)*cpw]
				copy(dRow[:cw], sRow)
				last := sRow[cw-1]
				for x := cw; x < cpw; x++ {
					dRow[x] = last
				}
			}
			if subBuf != nil {
				putFilterBuf(subBuf)
			}
			invDQC := dm.invMatrixF32(dctTypes[dct8x8].quantIdx, c)
			qbC := oim.QuantBias[c]
			invMDC := 1.0 / mDC[c]
			var coeffs [64]float32
			for by := range cbh {
				for bx := range cbw {
					bi := by*cbw + bx
					gbx := bx << vd.chanHShift[c]
					gby := by << vd.chanVShift[c]
					blkMul := vd.blockMeta[gby*vd.blocksW+gbx].hfMul
					invMulC := float32(float64(blkMul) * gsDiv65536 * invQMScale[c])
					samplesToTransformCoeffsStridedF32(cpad, cpw, bx*8, by*8, coeffs[:], nil, nil, dct8x8)
					qdc := roundClampInt32(float64(coeffs[0]) * invMDC)
					vd.lfQuant[c][bi] = qdc
					vd.lfPlanes[c][bi] = float64(qdc) * mDC[c]
					var qBuf [64]int32
					anyAC := quantizeACBlockF32(coeffs[:], invDQC, nil, nil, qBuf[:], 8, 8, 1, 1, invMulC, 0, qbC, qbn32, &biasLUT64[c])
					if anyAC && effort >= 6 {
						anyAC = pruneTailACCoeffsInvF32(coeffs[:], invDQC, qBuf[:], ord8, 1, invMulC, qbC)
					}
					if anyAC {
						qArr := subAlloc.alloc(64)
						copy(qArr, qBuf[:])
						vd.blockCoeffs[c][bi] = qArr
					}
				}
			}
			putFilterBuf(cpadBuf)
		}
		subAlloc.flush(vd)
	} else {
		var padBufs [3]*float32Buf
		var padded [3][]float32
		inPlacePad := !directPadded && srcPoolBufs[0] != nil
		if directPadded || inPlacePad {
			padded = srcP
		} else {
			for c := range 3 {
				padBufs[c] = getFilterBuf(padW * padH)
				padded[c] = padBufs[c].data
			}
			defer func() {
				for c := range 3 {
					putFilterBuf(padBufs[c])
				}
			}()
		}
		if inPlacePad {
			if err := runWorkers(ctx, opts.Workers, 3, func(_ context.Context, c int) error {
				dst := padded[c]
				for y := h - 1; y >= 0; y-- {
					dOff := y * padW
					sOff := y * w
					if dOff != sOff {
						copy(dst[dOff:dOff+w], dst[sOff:sOff+w])
					}
					if w < padW {
						last := dst[dOff+w-1]
						for x := w; x < padW; x++ {
							dst[dOff+x] = last
						}
					}
				}
				if h < padH {
					lastRow := dst[(h-1)*padW : h*padW]
					for y := h; y < padH; y++ {
						copy(dst[y*padW:(y+1)*padW], lastRow)
					}
				}
				return nil
			}); err != nil {
				vd.release()
				return nil, nil, err
			}
		}
		numBlocksTotal := bw * bh
		statSlab := getVarDCTF64Slab(6 * numBlocksTotal)
		defer putVarDCTF64Slab(statSlab)
		var blkSum, blkSumSq [3][]float64
		for c := range 3 {
			blkSum[c] = statSlab.data[c*numBlocksTotal : (c+1)*numBlocksTotal]
			blkSumSq[c] = statSlab.data[(c+3)*numBlocksTotal : (c+4)*numBlocksTotal]
		}
		needCopyPad := !directPadded && !inPlacePad
		if err := runBandWorkers(ctx, opts.Workers, bh, 4, func(by0, by1 int) {
			for c := range 3 {
				src := srcP[c]
				dst := padded[c]
				bSum := blkSum[c]
				bSq := blkSumSq[c]
				for by := by0; by < by1; by++ {
					yStart := by * 8
					if needCopyPad {
						for dy := range 8 {
							y := yStart + dy
							sy := min(y, h-1)
							sRow := src[sy*w : (sy+1)*w]
							dRow := dst[y*padW : (y+1)*padW]
							copy(dRow[:w], sRow)
							if w < padW {
								last := sRow[w-1]
								for x := w; x < padW; x++ {
									dRow[x] = last
								}
							}
						}
					}
					rowOff := by * bw
					for bx := range bw {
						px0 := bx * 8
						var s, sq float64
						for dy := range 8 {
							row := dst[(yStart+dy)*padW+px0 : (yStart+dy)*padW+px0+8]
							v0, v1, v2, v3 := float64(row[0]), float64(row[1]), float64(row[2]), float64(row[3])
							v4, v5, v6, v7 := float64(row[4]), float64(row[5]), float64(row[6]), float64(row[7])
							s += v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7
							sq += v0*v0 + v1*v1 + v2*v2 + v3*v3 + v4*v4 + v5*v5 + v6*v6 + v7*v7
						}
						bSum[rowOff+bx] = s
						bSq[rowOff+bx] = sq
					}
				}
			}
		}); err != nil {
			vd.release()
			return nil, nil, err
		}
		if needCopyPad {
			releaseSrcPool()
		}
		gd := fh.groupDim()
		gBlocks := gd / 8
		numGX := (bw + gBlocks - 1) / gBlocks
		numGY := (bh + gBlocks - 1) / gBlocks
		numGroups := numGX * numGY
		isYCbCrOrNonXYB := fh.doYCbCr || !hdr.xybEncoded
		canLargeDCT := effort >= 5 && !fh.doYCbCr && hdr.xybEncoded && !force8x8 && ds < 4
		if err := runBandWorkers(ctx, opts.Workers, numGroups, 1, func(g0, g1 int) {
			var covStack [1024]bool
			var psStack [6 * 33 * 33]float64
			for g := g0; g < g1; g++ {
				gy := g / numGX
				gx := g % numGX
				bx0 := gx * gBlocks
				by0 := gy * gBlocks
				gw := min(gBlocks, bw-bx0)
				gh := min(gBlocks, bh-by0)
				var covered []bool
				if gw*gh <= len(covStack) {
					covered = covStack[:gw*gh]
					clear(covered)
				} else {
					covered = make([]bool, gw*gh)
				}
				psW := gw + 1
				psN := (gh + 1) * psW
				var psData []float64
				if 6*psN <= len(psStack) {
					psData = psStack[:6*psN]
					clear(psData)
				} else {
					psData = make([]float64, 6*psN)
				}
				var psS, psQ [3][]float64
				for c := range 3 {
					sTbl := psData[c*psN : (c+1)*psN]
					qTbl := psData[(c+3)*psN : (c+4)*psN]
					psS[c] = sTbl
					psQ[c] = qTbl
					bSum := blkSum[c]
					bSq := blkSumSq[c]
					for lby := range gh {
						rowIdx := (by0+lby)*bw + bx0
						prevR := lby * psW
						curR := (lby + 1) * psW
						var runS, runQ float64
						for lbx := range gw {
							runS += bSum[rowIdx+lbx]
							runQ += bSq[rowIdx+lbx]
							sTbl[curR+lbx+1] = sTbl[prevR+lbx+1] + runS
							qTbl[curR+lbx+1] = qTbl[prevR+lbx+1] + runQ
						}
					}
				}
				isFreeRect := func(lbx, lby, rx, ry int) bool {
					if lbx+rx > gw || lby+ry > gh {
						return false
					}
					for dy := range ry {
						rowOff := (lby + dy) * gw
						for dx := range rx {
							if covered[rowOff+lbx+dx] {
								return false
							}
						}
					}
					return true
				}
				chanVar := func(c, lbx, lby, cx, cy int) float64 {
					r1 := lby * psW
					r2 := (lby + cy) * psW
					c1 := lbx
					c2 := lbx + cx
					s := psS[c][r2+c2] - psS[c][r1+c2] - psS[c][r2+c1] + psS[c][r1+c1]
					sq := psQ[c][r2+c2] - psQ[c][r1+c2] - psQ[c][r2+c1] + psQ[c][r1+c1]
					invN := 1.0 / float64(cx*cy*64)
					mean := s * invN
					v := sq*invN - mean*mean
					if v < 0 {
						return 0
					}
					return v
				}
				rectVar := func(lbx, lby, cx, cy int) float64 {
					vy := chanVar(1, lbx, lby, cx, cy)
					if isYCbCrOrNonXYB {
						vcb := chanVar(0, lbx, lby, cx, cy)
						vcr := chanVar(2, lbx, lby, cx, cy)
						return max(vy, max(vcb, vcr))
					}
					vx := chanVar(0, lbx, lby, cx, cy) * 6.0
					vb := chanVar(2, lbx, lby, cx, cy) * 1.5
					return max(vy, max(vx, vb))
				}
				for lby := range gh {
					by := by0 + lby
					for lbx := range gw {
						if covered[lby*gw+lbx] {
							continue
						}
						bx := bx0 + lbx
						dt := uint8(dct8x8)
						cx, cy := 1, 1
						if canLargeDCT {
							switch {
							case ds == 0 && effort >= 9 && isFreeRect(lbx, lby, 32, 32) && rectVar(lbx, lby, 32, 32) < 0.000008*dist:
								dt, cx, cy = dct256x256, 32, 32
							case ds == 0 && effort >= 9 && isFreeRect(lbx, lby, 32, 16) && rectVar(lbx, lby, 32, 16) < 0.000011*dist:
								dt, cx, cy = dct128x256, 32, 16
							case ds == 0 && effort >= 9 && isFreeRect(lbx, lby, 16, 32) && rectVar(lbx, lby, 16, 32) < 0.000011*dist:
								dt, cx, cy = dct256x128, 16, 32
							case ds == 0 && effort >= 9 && isFreeRect(lbx, lby, 16, 16) && rectVar(lbx, lby, 16, 16) < 0.000015*dist:
								dt, cx, cy = dct128x128, 16, 16
							case ds == 0 && effort >= 9 && isFreeRect(lbx, lby, 16, 8) && rectVar(lbx, lby, 16, 8) < 0.000025*dist:
								dt, cx, cy = dct64x128, 16, 8
							case ds == 0 && effort >= 9 && isFreeRect(lbx, lby, 8, 16) && rectVar(lbx, lby, 8, 16) < 0.000025*dist:
								dt, cx, cy = dct128x64, 8, 16
							case ds == 0 && effort >= 8 && isFreeRect(lbx, lby, 8, 8) && rectVar(lbx, lby, 8, 8) < 0.00004*dist:
								dt, cx, cy = dct64x64, 8, 8
							case ds == 0 && effort >= 8 && isFreeRect(lbx, lby, 8, 4) && rectVar(lbx, lby, 8, 4) < 0.00007*dist:
								dt, cx, cy = dct32x64, 8, 4
							case ds == 0 && effort >= 8 && isFreeRect(lbx, lby, 4, 8) && rectVar(lbx, lby, 4, 8) < 0.00007*dist:
								dt, cx, cy = dct64x32, 4, 8
							case ds <= 1 && isFreeRect(lbx, lby, 4, 4) && rectVar(lbx, lby, 4, 4) < 0.00015*dist:
								dt, cx, cy = dct32x32, 4, 4
							case ds <= 1 && effort >= 7 && isFreeRect(lbx, lby, 4, 2) && rectVar(lbx, lby, 4, 2) < 0.00025*dist:
								dt, cx, cy = dct16x32, 4, 2
							case ds <= 1 && effort >= 7 && isFreeRect(lbx, lby, 2, 4) && rectVar(lbx, lby, 2, 4) < 0.00025*dist:
								dt, cx, cy = dct32x16, 2, 4
							case ds <= 1 && effort >= 7 && isFreeRect(lbx, lby, 4, 1) && rectVar(lbx, lby, 4, 1) < 0.00032*dist:
								dt, cx, cy = dct8x32, 4, 1
							case ds <= 1 && effort >= 7 && isFreeRect(lbx, lby, 1, 4) && rectVar(lbx, lby, 1, 4) < 0.00032*dist:
								dt, cx, cy = dct32x8, 1, 4
							case isFreeRect(lbx, lby, 2, 2) && rectVar(lbx, lby, 2, 2) < 0.0006*dist:
								dt, cx, cy = dct16x16, 2, 2
							case effort >= 7 && isFreeRect(lbx, lby, 2, 1) && rectVar(lbx, lby, 2, 1) < 0.0008*dist:
								dt, cx, cy = dct8x16, 2, 1
							case effort >= 7 && isFreeRect(lbx, lby, 1, 2) && rectVar(lbx, lby, 1, 2) < 0.0008*dist:
								dt, cx, cy = dct16x8, 1, 2
							}
						}
						v8 := rectVar(lbx, lby, cx, cy)
						hfG, pkG, yM := computeBlockMasking(padded[1], padW, bx*8, by*8, cx*8, cy*8)
						mul, sh := computeAdaptiveQuantAndSharp(baseHFMul, v8, hfG, pkG, yM, dt, fh.doYCbCr)
						for dy := range cy {
							for dx := range cx {
								covered[(lby+dy)*gw+(lbx+dx)] = true
								idx := (by+dy)*bw + (bx + dx)
								vd.blockMeta[idx] = vardctBlockMeta{
									dctType: dt,
									hfMul:   mul,
									isStart: dx == 0 && dy == 0,
								}
								vd.sharpness[idx] = sh
							}
						}
					}
				}
			}
		}); err != nil {
			vd.release()
			return nil, nil, err
		}
		if fh.restoration.Gaborish {
			applyInverseGaborishWorkers(padded, padW, padH, fh.restoration, opts.Workers)
		}
		qbYBase := float64(oim.QuantBias[1])
		if !fh.doYCbCr && hdr.xybEncoded && effort >= 8 && !force8x8 && ds < 2 {
			if err := runBandWorkers(ctx, opts.Workers, bh, 4, func(by0, by1 int) {
				for by := by0; by < by1; by++ {
					for bx := range bw {
						bi := by*bw + bx
						meta := vd.blockMeta[bi]
						if !meta.isStart || meta.dctType != dct8x8 {
							continue
						}
						vy := blockRectVariance(padded[1], padW, bx*8, by*8, 8, 8)
						vx := blockRectVariance(padded[0], padW, bx*8, by*8, 8, 8) * 6.0
						vb := blockRectVariance(padded[2], padW, bx*8, by*8, 8, 8) * 1.5
						v8 := max(vy, max(vx, vb))
						if v8 > 0.03 {
							mulY := (invGS / float64(meta.hfMul)) * qmScale[1]
							dt := selectBestSmallDCT(padded[1], padW, bx*8, by*8, v8, dm, mulY, qbYBase, qbn, effort)
							vd.blockMeta[bi].dctType = dt
							if dt != dct8x8 && vd.sharpness[bi] > 2 {
								vd.sharpness[bi] = 2
							}
						}
					}
				}
			}); err != nil {
				vd.release()
				return nil, nil, err
			}
		}
		kXLF := float64(corr.baseCorrX)
		kBLF := float64(corr.baseCorrB)
		invMDC0, invMDC1, invMDC2 := 1.0/mDC[0], 1.0/mDC[1], 1.0/mDC[2]
		invColourFactor := 1.0 / float64(corr.colourFactor)
		colourFactorF := float64(corr.colourFactor)
		var lfRawBuf *float64Buf
		var lfRaw [3][]float64
		if resolveLF != nil {
			lfRawBuf = getVarDCTF64Slab(3 * numBlocksTotal)
			defer putVarDCTF64Slab(lfRawBuf)
			lfRaw = [3][]float64{
				lfRawBuf.data[0:numBlocksTotal],
				lfRawBuf.data[numBlocksTotal : 2*numBlocksTotal],
				lfRawBuf.data[2*numBlocksTotal : 3*numBlocksTotal],
			}
		}
		var dqCacheF32 [17][3][]float32
		var invDQCacheF32 [17][3][]float32
		for qIdx := range 17 {
			for c := range 3 {
				dqCacheF32[qIdx][c] = dm.matrixF32(qIdx, c)
				invDQCacheF32[qIdx][c] = dm.invMatrixF32(qIdx, c)
			}
		}
		doCfL := effort >= 5 && !fh.doYCbCr
		needPrune := effort >= 6 && !force8x8
		qbX := oim.QuantBias[0]
		qbY := oim.QuantBias[1]
		qbB := oim.QuantBias[2]
		kXLF32 := float32(kXLF)
		kBLF32 := float32(kBLF)
		type sbBlockRec struct {
			bi      int
			off     int
			size    int
			dctType uint8
			hfMul   int32
			hasRecY bool
		}
		totalCorr := vd.corrH * vd.corrW
		if err := runBandWorkers(ctx, opts.Workers, totalCorr, 1, func(t0, t1 int) {
			wb := getVarDCTEncSBWork()
			defer putVarDCTEncSBWork(wb)
			var sbRecs [64]sbBlockRec
			sampBuf := wb.samp
			rawYBuf := wb.rawY
			scratchBuf := wb.scratch
			lfBuf := wb.lf
			qYBuf, qXBuf, qBBuf := wb.qY, wb.qX, wb.qB
			resXBuf, resBBuf := wb.resX, wb.resB
			sbRawXBuf := wb.sbRawX
			sbRawBBuf := wb.sbRawB
			sbRecYBuf := wb.sbRecY
			var slabAlloc vardctInt32SlabAlloc
			for ti := t0; ti < t1; ti++ {
				cy64 := ti / vd.corrW
				cx64 := ti % vd.corrW
				byStart, byEnd := cy64*8, min(bh, (cy64+1)*8)
				bxStart, bxEnd := cx64*8, min(bw, (cx64+1)*8)
				var sumYYX, sumXY, sumWX, sumYYB, sumBY, sumWB float64
				nSB := 0
				sbOff := 0
				for by := byStart; by < byEnd; by++ {
					for bx := bxStart; bx < bxEnd; bx++ {
						bi := by*bw + bx
						meta := vd.blockMeta[bi]
						if !meta.isStart {
							continue
						}
						info := dctTypes[meta.dctType]
						cx, cy := info.coveredX, info.coveredY
						cCols, cRows := info.coeffCols, info.coeffRows
						lfx, lfy := cCols/8, cRows/8
						size := cCols * cRows
						if size > 64 && len(sampBuf) < size {
							sampBuf = make([]float32, size)
							wb.samp = sampBuf
						}
						if len(rawYBuf) < size {
							rawYBuf = make([]float32, size)
							wb.rawY = rawYBuf
						}
						if size > 64 && len(scratchBuf) < 4*size {
							scratchBuf = make([]float32, 4*size)
							wb.scratch = scratchBuf
						}
						if cx*cy > len(lfBuf) {
							lfBuf = make([]float32, cx*cy)
							wb.lf = lfBuf
						}
						if len(qYBuf) < size {
							qYBuf = make([]int32, size)
							qXBuf = make([]int32, size)
							qBBuf = make([]int32, size)
							wb.qY, wb.qX, wb.qB = qYBuf, qXBuf, qBBuf
						}
						if needPrune && len(resXBuf) < size {
							resXBuf = make([]float32, size)
							resBBuf = make([]float32, size)
							wb.resX, wb.resB = resXBuf, resBBuf
						}
						rawY := rawYBuf[:size]
						lfBlk := lfBuf[:cx*cy]
						var rawX, rawB, recY []float32
						if doCfL {
							if sbOff+size > len(sbRawXBuf) {
								newCap := max(len(sbRawXBuf)*2, sbOff+size)
								nx := make([]float32, newCap)
								copy(nx, sbRawXBuf[:sbOff])
								sbRawXBuf = nx
								nb := make([]float32, newCap)
								copy(nb, sbRawBBuf[:sbOff])
								sbRawBBuf = nb
								ny := make([]float32, newCap)
								copy(ny, sbRecYBuf[:sbOff])
								sbRecYBuf = ny
								wb.sbRawX, wb.sbRawB, wb.sbRecY = sbRawXBuf, sbRawBBuf, sbRecYBuf
							}
							rawX = sbRawXBuf[sbOff : sbOff+size]
							rawB = sbRawBBuf[sbOff : sbOff+size]
							recY = sbRecYBuf[sbOff : sbOff+size]
						} else {
							if len(sbRawXBuf) < size {
								sbRawXBuf = make([]float32, size)
								sbRawBBuf = make([]float32, size)
								sbRecYBuf = make([]float32, size)
								wb.sbRawX, wb.sbRawB, wb.sbRecY = sbRawXBuf, sbRawBBuf, sbRecYBuf
							}
							rawX = sbRawXBuf[:size]
							rawB = sbRawBBuf[:size]
							recY = sbRecYBuf[:size]
						}
						px0, py0 := bx*8, by*8
						dt := int(meta.dctType)
						samplesToTransformCoeffsStridedF32(padded[1], padW, px0, py0, rawY, sampBuf, scratchBuf, dt)
						extractLFIntoF32(rawY, lfBlk, scratchBuf, dt)
						if resolveLF != nil {
							if cx == 1 && cy == 1 {
								lfRaw[1][bi] = float64(lfBlk[0])
							} else {
								for dy := range cy {
									for dx := range cx {
										lfRaw[1][(by+dy)*bw+(bx+dx)] = float64(lfBlk[dy*cx+dx])
									}
								}
							}
						} else {
							if cx == 1 && cy == 1 {
								qy := roundClampInt32(float64(lfBlk[0]) * invMDC1)
								vd.lfQuant[1][bi] = qy
								vd.lfPlanes[1][bi] = float64(qy) * mDC[1]
							} else {
								for dy := range cy {
									for dx := range cx {
										idx := (by+dy)*bw + (bx + dx)
										qy := roundClampInt32(float64(lfBlk[dy*cx+dx]) * invMDC1)
										vd.lfQuant[1][idx] = qy
										vd.lfPlanes[1][idx] = float64(qy) * mDC[1]
									}
								}
							}
						}
						samplesToTransformCoeffsStridedF32(padded[0], padW, px0, py0, rawX, sampBuf, scratchBuf, dt)
						extractLFIntoF32(rawX, lfBlk, scratchBuf, dt)
						if resolveLF != nil {
							if cx == 1 && cy == 1 {
								lfRaw[0][bi] = float64(lfBlk[0])
							} else {
								for dy := range cy {
									for dx := range cx {
										lfRaw[0][(by+dy)*bw+(bx+dx)] = float64(lfBlk[dy*cx+dx])
									}
								}
							}
						} else {
							if cx == 1 && cy == 1 {
								recYLF := vd.lfPlanes[1][bi]
								qx := roundClampInt32((float64(lfBlk[0]) - kXLF*recYLF) * invMDC0)
								vd.lfQuant[0][bi] = qx
								vd.lfPlanes[0][bi] = float64(qx)*mDC[0] + kXLF*recYLF
							} else {
								for dy := range cy {
									for dx := range cx {
										idx := (by+dy)*bw + (bx + dx)
										recYLF := vd.lfPlanes[1][idx]
										qx := roundClampInt32((float64(lfBlk[dy*cx+dx]) - kXLF*recYLF) * invMDC0)
										vd.lfQuant[0][idx] = qx
										vd.lfPlanes[0][idx] = float64(qx)*mDC[0] + kXLF*recYLF
									}
								}
							}
						}
						samplesToTransformCoeffsStridedF32(padded[2], padW, px0, py0, rawB, sampBuf, scratchBuf, dt)
						extractLFIntoF32(rawB, lfBlk, scratchBuf, dt)
						if resolveLF != nil {
							if cx == 1 && cy == 1 {
								lfRaw[2][bi] = float64(lfBlk[0])
							} else {
								for dy := range cy {
									for dx := range cx {
										lfRaw[2][(by+dy)*bw+(bx+dx)] = float64(lfBlk[dy*cx+dx])
									}
								}
							}
						} else {
							if cx == 1 && cy == 1 {
								recYLF := vd.lfPlanes[1][bi]
								qb := roundClampInt32((float64(lfBlk[0]) - kBLF*recYLF) * invMDC2)
								vd.lfQuant[2][bi] = qb
								vd.lfPlanes[2][bi] = float64(qb)*mDC[2] + kBLF*recYLF
							} else {
								for dy := range cy {
									for dx := range cx {
										idx := (by+dy)*bw + (bx + dx)
										recYLF := vd.lfPlanes[1][idx]
										qb := roundClampInt32((float64(lfBlk[dy*cx+dx]) - kBLF*recYLF) * invMDC2)
										vd.lfQuant[2][idx] = qb
										vd.lfPlanes[2][idx] = float64(qb)*mDC[2] + kBLF*recYLF
									}
								}
							}
						}
						mulBase := invHFMulLUT[meta.hfMul]
						invMulBase := float64(meta.hfMul) * gsDiv65536
						mulY32 := float32(mulBase * qmScale[1])
						invMulY32 := float32(invMulBase * invQMScale[1])
						dqY := dqCacheF32[info.quantIdx][1]
						invDQY := invDQCacheF32[info.quantIdx][1]
						qY := qYBuf[:size]
						anyY := quantizeACBlockF32(rawY, invDQY, nil, nil, qY, cCols, cRows, lfx, lfy, invMulY32, 0, qbY, qbn32, &biasLUT64[1])
						if anyY && needPrune {
							anyY = pruneTailACCoeffsInvF32(rawY, invDQY, qY, naturalCoeffOrder(info.orderID), lfx*lfy, invMulY32, qbY)
						}
						if anyY {
							outY := slabAlloc.alloc(size)
							copy(outY, qY)
							vd.blockCoeffs[1][bi] = outY
							clear(recY)
							for pos, qv := range outY {
								if qv != 0 {
									recY[pos] = dequantizeACCoeffLUTF32(qv, mulY32*dqY[pos], qbn32, &biasLUT32[1])
								}
							}
						}
						if !doCfL {
							invMulX32 := float32(invMulBase * invQMScale[0])
							invMulB32 := float32(invMulBase * invQMScale[2])
							invDQX := invDQCacheF32[info.quantIdx][0]
							invDQB := invDQCacheF32[info.quantIdx][2]
							qX := qXBuf[:size]
							qB := qBBuf[:size]
							var resX, resB []float32
							var recYArg []float32
							if anyY {
								recYArg = recY
								if needPrune {
									resX = resXBuf[:size]
									resB = resBBuf[:size]
								}
							}
							anyX := quantizeACBlockF32(rawX, invDQX, recYArg, resX, qX, cCols, cRows, lfx, lfy, invMulX32, kXLF32, qbX, qbn32, &biasLUT64[0])
							anyB := quantizeACBlockF32(rawB, invDQB, recYArg, resB, qB, cCols, cRows, lfx, lfy, invMulB32, kBLF32, qbB, qbn32, &biasLUT64[2])
							if anyX && needPrune {
								pruneSrcX := rawX
								if anyY {
									pruneSrcX = resX
								}
								anyX = pruneTailACCoeffsInvF32(pruneSrcX, invDQX, qX, naturalCoeffOrder(info.orderID), lfx*lfy, invMulX32, qbX)
							}
							if anyB && needPrune {
								pruneSrcB := rawB
								if anyY {
									pruneSrcB = resB
								}
								anyB = pruneTailACCoeffsInvF32(pruneSrcB, invDQB, qB, naturalCoeffOrder(info.orderID), lfx*lfy, invMulB32, qbB)
							}
							if anyX {
								outX := slabAlloc.alloc(size)
								copy(outX, qX)
								vd.blockCoeffs[0][bi] = outX
							}
							if anyB {
								outB := slabAlloc.alloc(size)
								copy(outB, qB)
								vd.blockCoeffs[2][bi] = outB
							}
							continue
						}
						if anyY {
							mulX := mulBase * qmScale[0]
							mulB := mulBase * qmScale[2]
							dqX := dqCacheF32[info.quantIdx][0]
							dqB := dqCacheF32[info.quantIdx][2]
							for y := range cRows {
								rOff := y * cCols
								xStart := 0
								if y < lfy {
									xStart = lfx
								}
								for x := xStart; x < cCols; x++ {
									pos := rOff + x
									ry := float64(recY[pos])
									if ry == 0 {
										continue
									}
									sx := mulX * float64(dqX[pos])
									sb := mulB * float64(dqB[pos])
									sx2 := sx * sx
									sb2 := sb * sb
									wx := 1.0 / (sx2 + 1e-8)
									wb := 1.0 / (sb2 + 1e-8)
									ry2 := ry * ry
									sumYYX += wx * ry2
									sumXY += wx * (float64(rawX[pos]) - kXLF*ry) * ry
									sumWX += wx * sx2
									sumYYB += wb * ry2
									sumBY += wb * (float64(rawB[pos]) - kBLF*ry) * ry
									sumWB += wb * sb2
								}
							}
						}
						sbRecs[nSB] = sbBlockRec{
							bi:      bi,
							off:     sbOff,
							size:    size,
							dctType: meta.dctType,
							hfMul:   meta.hfMul,
							hasRecY: anyY,
						}
						nSB++
						sbOff += size
					}
				}
				if !doCfL {
					continue
				}
				if sumYYX > 1e-6 {
					dx := int32(math.Round((sumXY / (sumYYX + 0.02*sumWX)) * colourFactorF))
					if dx < -128 {
						dx = -128
					} else if dx > 127 {
						dx = 127
					}
					vd.xFromY[ti] = dx
				}
				if sumYYB > 1e-6 {
					db := int32(math.Round((sumBY / (sumYYB + 0.02*sumWB)) * colourFactorF))
					if db < -128 {
						db = -128
					} else if db > 127 {
						db = 127
					}
					vd.bFromY[ti] = db
				}
				kX32 := float32(kXLF + float64(vd.xFromY[ti])*invColourFactor)
				kB32 := float32(kBLF + float64(vd.bFromY[ti])*invColourFactor)
				for ri := range nSB {
					rec := sbRecs[ri]
					info := dctTypes[rec.dctType]
					cCols, cRows := info.coeffCols, info.coeffRows
					lfx, lfy := cCols/8, cRows/8
					size := rec.size
					rawX := sbRawXBuf[rec.off : rec.off+size]
					rawB := sbRawBBuf[rec.off : rec.off+size]
					var recY, resX, resB []float32
					if rec.hasRecY {
						recY = sbRecYBuf[rec.off : rec.off+size]
						if needPrune {
							resX = resXBuf[:size]
							resB = resBBuf[:size]
						}
					}
					invMulBase := float64(rec.hfMul) * gsDiv65536
					invMulX32 := float32(invMulBase * invQMScale[0])
					invMulB32 := float32(invMulBase * invQMScale[2])
					invDQX := invDQCacheF32[info.quantIdx][0]
					invDQB := invDQCacheF32[info.quantIdx][2]
					qX := qXBuf[:size]
					qB := qBBuf[:size]
					anyX := quantizeACBlockF32(rawX, invDQX, recY, resX, qX, cCols, cRows, lfx, lfy, invMulX32, kX32, qbX, qbn32, &biasLUT64[0])
					anyB := quantizeACBlockF32(rawB, invDQB, recY, resB, qB, cCols, cRows, lfx, lfy, invMulB32, kB32, qbB, qbn32, &biasLUT64[2])
					if anyX && needPrune {
						pruneSrcX := rawX
						if recY != nil {
							pruneSrcX = resX
						}
						anyX = pruneTailACCoeffsInvF32(pruneSrcX, invDQX, qX, naturalCoeffOrder(info.orderID), lfx*lfy, invMulX32, qbX)
					}
					if anyB && needPrune {
						pruneSrcB := rawB
						if recY != nil {
							pruneSrcB = resB
						}
						anyB = pruneTailACCoeffsInvF32(pruneSrcB, invDQB, qB, naturalCoeffOrder(info.orderID), lfx*lfy, invMulB32, qbB)
					}
					if anyX {
						outX := slabAlloc.alloc(size)
						copy(outX, qX)
						vd.blockCoeffs[0][rec.bi] = outX
					}
					if anyB {
						outB := slabAlloc.alloc(size)
						copy(outB, qB)
						vd.blockCoeffs[2][rec.bi] = outB
					}
				}
			}
			slabAlloc.flush(vd)
		}); err != nil {
			vd.release()
			return nil, nil, err
		}
		if resolveLF != nil {
			recLF, err := resolveLF(lfRaw, bw, bh)
			if err != nil {
				vd.release()
				return nil, nil, err
			}
			for c := range 3 {
				copy(vd.lfPlanes[c], recLF[c])
			}
		}
	}
	var extraChans []modularChannel
	var extraQuant []int32
	if len(hdr.extraChannels) > 0 {
		if rawExtraSrc != nil && fh.frameType == FrameLF {
			extraChans = buildLFExtraModularChannels(rawExtraSrc, hdr, fh.lfLevel)
			extraQuant = computeExtraQuantSteps(hdr.extraChannels, opts)
		} else if len(raster.ExtraChannels) > 0 {
			extraChans = rasterToModularChannels(raster, hdr.bitDepth, hdr.extraChannels, fh.upsampling, fh.ecUpsampling, opts.AlreadyDownsampled, true)
			extraQuant = computeExtraQuantSteps(raster.ExtraChannels, opts)
		}
	}
	sections, err := encodeVarDCTCoreEx(ctx, fh, hdr, vd, lfDef, corrDef, raw8, extraChans, extraQuant, feat, opts.Workers, effort, ds)
	if err != nil {
		vd.release()
		return nil, nil, err
	}
	return sections, vd, nil
}

// buildLFExtraModularChannels 直接从原始全分辨率光栅按LF帧级数与DimShift一次性下采样构造扩展通道Modular切片
// 入参: srcRaster 原始全分辨率光栅, hdr 码流头, lfLevel 目标LF帧级别（1至4）
// 返回: []modularChannel 与目标LF帧分辨率严格匹配的扩展通道切片
func buildLFExtraModularChannels(srcRaster *Raster, hdr *codestreamHeader, lfLevel uint8) []modularChannel {
	chans := make([]modularChannel, len(hdr.extraChannels))
	for e, ec := range hdr.extraChannels {
		ds := int(ec.DimShift)
		ecShift := ds + 3*int(lfLevel)
		ew := (int(hdr.width) + (1 << ecShift) - 1) >> ecShift
		eh := (int(hdr.height) + (1 << ecShift) - 1) >> ecShift
		ed := make([]int32, ew*eh)
		avgP := downsamplePlaneBox(srcRaster.Planes[srcRaster.ColorChannels+e], srcRaster.Width, srcRaster.Height, ew, eh)
		for i, v := range avgP {
			ed[i] = floatToModularInt(v, ec.BitDepth)
		}
		chans[e] = modularChannel{w: ew, h: eh, hshift: ds, vshift: ds, data: ed}
	}
	return chans
}

// encodeModularLFFrameWithDequant 按自定义高精度lfDequant编码独立Modular低频参考帧并返回解码端精确重建平面
// 入参: ctx 控制取消的Context, targetLF 目标XYB低频平面, lfW 低频平面宽度, lfH 低频平面高度, srcRaster 原始全分辨率光栅, hdr 码流头, lfLevel 目标LF帧级别（1至4）, lfDequant 期望的低频反量化乘数, workers 并发工作Goroutine数量
// 返回: []byte 完整Modular LF帧字节切片, [3][]float64 与解码端严格一致的重建XYB平面, error 编码错误
func encodeModularLFFrameWithDequant(
	ctx context.Context,
	targetLF [3][]float64,
	lfW, lfH int,
	srcRaster *Raster,
	hdr *codestreamHeader,
	lfLevel uint8,
	lfDequant [3]float32,
	workers int,
) ([]byte, [3][]float64, error) {
	lfFH := &frameHeader{
		frameType:      FrameLF,
		encoding:       EncodingModular,
		lfLevel:        lfLevel,
		upsampling:     1,
		ecUpsampling:   make([]uint32, len(hdr.extraChannels)),
		groupSizeShift: 1,
		xQMScale:       2,
		bQMScale:       2,
		passes:         PassesInfo{NumPasses: 1},
		width:          hdr.width,
		height:         hdr.height,
		isLast:         false,
		restoration:    RestorationFilter{Gaborish: false, EPFIters: 0, EPFSigmaModular: 1.0},
	}
	for i := range lfFH.ecUpsampling {
		lfFH.ecUpsampling[i] = 1
	}
	cw, ch := lfFH.codedSize()
	var qDequant [3]float32
	for c := range 3 {
		qDequant[c] = f16ToF32(f32ToF16(lfDequant[c]*128.0)) / 128.0
	}
	yData := make([]int32, cw*ch)
	xData := make([]int32, cw*ch)
	bData := make([]int32, cw*ch)
	var recLF [3][]float64
	for c := range 3 {
		recLF[c] = make([]float64, cw*ch)
	}
	clampI32 := func(v float64) int32 {
		if math.IsNaN(v) {
			return 0
		}
		if v < float64(math.MinInt32/2) {
			return math.MinInt32 / 2
		}
		if v > float64(math.MaxInt32/2) {
			return math.MaxInt32 / 2
		}
		return int32(math.Round(v))
	}
	mx, my, mb := float64(qDequant[0]), float64(qDequant[1]), float64(qDequant[2])
	for y := range ch {
		sy := min(y, lfH-1)
		for x := range cw {
			sx := min(x, lfW-1)
			si := sy*lfW + sx
			di := y*cw + x
			yv := clampI32(targetLF[1][si] / my)
			xv := clampI32(targetLF[0][si] / mx)
			bv := clampI32(targetLF[2][si]/mb) - yv
			yData[di] = yv
			xData[di] = xv
			bData[di] = bv
			recLF[0][di] = float64(xv) * mx
			recLF[1][di] = float64(yv) * my
			recLF[2][di] = float64(bv+yv) * mb
		}
	}
	chans := []modularChannel{
		{w: cw, h: ch, data: yData},
		{w: cw, h: ch, data: xData},
		{w: cw, h: ch, data: bData},
	}
	if len(hdr.extraChannels) > 0 {
		chans = append(chans, buildLFExtraModularChannels(srcRaster, hdr, lfLevel)...)
	}
	cfg := modularEncodeConfig{
		predictor: safeExtraModularPredictor(hdr),
		useANS:    true,
		lfDequant: &qDequant,
	}
	sections, err := encodeModularFrameSections(ctx, chans, cfg, lfFH, hdr, nil, workers)
	if err != nil {
		return nil, recLF, err
	}
	bw := newBitWriter(cw*ch*4 + 256)
	if err := writeFrameWithSections(bw, lfFH, hdr, sections, false, nil); err != nil {
		return nil, recLF, err
	}
	return bw.bytes(), recLF, nil
}

// encodeLFFrameChain 自底向上递归编码1至4级闭环独立LF参考帧并返回所有帧字节与最低层精确重建平面
// 入参: ctx 控制取消的Context, targetLF 当前层目标XYB低频平面, lfW 当前层宽度, lfH 当前层高度, srcRaster 原始全分辨率光栅, hdr 码流头, opts 主帧编码选项, level 当前LF级别（1至4）, maxLevel 请求的最大LF级数（1至4）
// 返回: [][]byte 按码流写入顺序（高层到低层）排列的LF帧字节列表, [3][]float64 当前层解码端真实重建XYB平面, error 编码错误
func encodeLFFrameChain(
	ctx context.Context,
	targetLF [3][]float64,
	lfW, lfH int,
	srcRaster *Raster,
	hdr *codestreamHeader,
	opts EncodeOptions,
	level uint8,
	maxLevel uint8,
) ([][]byte, [3][]float64, error) {
	if level >= maxLevel || (lfW <= 1 && lfH <= 1) {
		dist := distanceFromOptions(opts)
		lfDequant := [3]float32{1.0 / 4096.0, 1.0 / 1024.0, 1.0 / 1024.0}
		if dist <= 1.5 {
			lfDequant = [3]float32{1.0 / 8192.0, 1.0 / 2048.0, 1.0 / 2048.0}
		}
		b, rec, err := encodeModularLFFrameWithDequant(ctx, targetLF, lfW, lfH, srcRaster, hdr, level, lfDequant, opts.Workers)
		if err != nil {
			return nil, [3][]float64{}, err
		}
		return [][]byte{b}, rec, nil
	}
	lfFH := &frameHeader{
		frameType:      FrameLF,
		encoding:       EncodingVarDCT,
		flags:          FlagUseLFFrame | FlagSkipAdaptiveLFSmoothing,
		lfLevel:        level,
		upsampling:     1,
		ecUpsampling:   make([]uint32, len(hdr.extraChannels)),
		groupSizeShift: 1,
		xQMScale:       4,
		bQMScale:       3,
		passes:         PassesInfo{NumPasses: 1},
		width:          hdr.width,
		height:         hdr.height,
		isLast:         false,
		restoration:    RestorationFilter{Gaborish: false, EPFIters: 0, EPFSigmaModular: 1.0},
	}
	for i := range lfFH.ecUpsampling {
		lfFH.ecUpsampling[i] = 1
	}
	cw, ch := lfFH.codedSize()
	planes := make([][]float32, 3)
	for c := range 3 {
		p := make([]float32, cw*ch)
		for y := range ch {
			sy := min(y, lfH-1)
			for x := range cw {
				sx := min(x, lfW-1)
				p[y*cw+x] = float32(targetLF[c][sy*lfW+sx])
			}
		}
		planes[c] = p
	}
	lfRaster := &Raster{
		Width:         cw,
		Height:        ch,
		ColorChannels: 3,
		BitDepth:      hdr.bitDepth,
		ColorEncoding: ColorEncoding{ColorSpace: ColorSpaceXYB},
		Planes:        planes,
	}
	lfHdr := *hdr
	lfHdr.colorEncoding = ColorEncoding{ColorSpace: ColorSpaceXYB}
	lfHdr.iccProfile = nil
	lfOpts := opts
	lfOpts.Distance = float32(min(0.06, max(0.015, distanceFromOptions(opts)*0.06)))
	lfOpts.Quality = 0
	lfOpts.Upsampling = 1
	lfOpts.ECUpsampling = nil
	lfOpts.AlreadyDownsampled = false
	lfOpts.ChromaSubsampling = ChromaSubsamplingNone
	lfOpts.Progressive = false
	lfOpts.ProgressiveAC = false
	lfOpts.QProgressiveAC = false
	lfOpts.ProgressiveDC = 0
	lfOpts.UseLFFrame = false
	lfOpts.CenterFirst = false
	lfOpts.CenterPoint = nil
	lfOpts.Patches = nil
	lfOpts.Splines = nil
	lfOpts.PhotonNoiseISO = 0
	lfOpts.NoiseLUT = nil
	var upperFrames [][]byte
	lfSections, vdLvl, err := encodeVarDCTFrameDataEx(ctx, lfRaster, &lfHdr, lfFH, lfOpts, nil, srcRaster, true, func(childRaw [3][]float64, childW, childH int) ([3][]float64, error) {
		var uErr error
		upperFrames, childRaw, uErr = encodeLFFrameChain(ctx, childRaw, childW, childH, srcRaster, hdr, opts, level+1, maxLevel)
		return childRaw, uErr
	})
	if err != nil {
		return nil, [3][]float64{}, err
	}
	defer vdLvl.release()
	vp, _, _, err := reconstructVarDCTPlanes(ctx, vdLvl, lfFH, &lfHdr, opts.Workers)
	if err != nil {
		return nil, [3][]float64{}, err
	}
	var recLF [3][]float64
	for c := range 3 {
		recLF[c] = make([]float64, cw*ch)
		for i := range cw * ch {
			recLF[c][i] = float64(vp[c][i])
		}
	}
	lfBW := newBitWriter(cw*ch*2 + 256)
	if err := writeFrameWithSections(lfBW, lfFH, hdr, lfSections, false, nil); err != nil {
		return nil, [3][]float64{}, err
	}
	return append(upperFrames, lfBW.bytes()), recLF, nil
}

// encodeVarDCTFrameWithOptionalLF 统一编码单帧VarDCT及其可选1至4级闭环LF参考帧并按顺序写入位流
// 入参: ctx 控制取消的Context, bw 目标位流写入器, raster 输入光栅图像, hdr 码流头, fh 当前帧头, opts 帧编码选项, feat 可选帧全局特征
// 返回: error 编码或写入错误
func encodeVarDCTFrameWithOptionalLF(
	ctx context.Context,
	bw *bitWriter,
	raster *Raster,
	hdr *codestreamHeader,
	fh *frameHeader,
	opts EncodeOptions,
	feat *frameFeaturesEncode,
) error {
	dcLevel := int(opts.ProgressiveDC)
	if opts.UseLFFrame && dcLevel == 0 {
		dcLevel = 1
	}
	if dcLevel > 4 {
		dcLevel = 4
	}
	canUseLF := dcLevel >= 1 && fh.upsampling == 1 && !fh.doYCbCr && !fh.haveCrop && hdr.xybEncoded
	if canUseLF {
		for e := range hdr.extraChannels {
			if e < len(fh.ecUpsampling) && fh.ecUpsampling[e] > 1 {
				canUseLF = false
				break
			}
		}
	}
	var lfFrames [][]byte
	var resolveLF func(lfRaw [3][]float64, lfW, lfH int) ([3][]float64, error)
	if canUseLF {
		fh.flags |= FlagUseLFFrame | FlagSkipAdaptiveLFSmoothing
		resolveLF = func(lfRaw [3][]float64, lfW, lfH int) ([3][]float64, error) {
			var err error
			var recLF [3][]float64
			lfFrames, recLF, err = encodeLFFrameChain(ctx, lfRaw, lfW, lfH, raster, hdr, opts, 1, uint8(dcLevel))
			return recLF, err
		}
	}
	sections, vd, err := encodeVarDCTFrameDataEx(ctx, raster, hdr, fh, opts, feat, nil, false, resolveLF)
	if vd != nil {
		vd.release()
	}
	if err != nil {
		return err
	}
	for _, lfBytes := range lfFrames {
		bw.writeBytesAligned(lfBytes)
	}
	return writeFrameWithSections(bw, fh, hdr, sections, opts.CenterFirst, opts.CenterPoint)
}

// downsamplePlaneBox 使用盒式区域均值将浮点平面下采样至目标尺寸
// 入参: src 源浮点平面, srcW 源宽度, srcH 源高度, dstW 目标宽度, dstH 目标高度
// 返回: []float32 下采样后的浮点平面
func downsamplePlaneBox(src []float32, srcW, srcH, dstW, dstH int) []float32 {
	out := make([]float32, dstW*dstH)
	for y := range dstH {
		sy0 := y * srcH / dstH
		sy1 := min(max(sy0+1, (y+1)*srcH/dstH), srcH)
		for x := range dstW {
			sx0 := x * srcW / dstW
			sx1 := min(max(sx0+1, (x+1)*srcW/dstW), srcW)
			var sum float64
			for sy := sy0; sy < sy1; sy++ {
				for sx := sx0; sx < sx1; sx++ {
					sum += float64(src[sy*srcW+sx])
				}
			}
			out[y*dstW+x] = float32(sum / float64((sy1-sy0)*(sx1-sx0)))
		}
	}
	return out
}

// roundClampInt32 在双精度浮点域处理NaN并钳位至int32范围后四舍五入转换
// 入参: v 待量化的浮点值
// 返回: int32 饱和四舍五入后的32位有符号整数
func roundClampInt32(v float64) int32 {
	if math.IsNaN(v) {
		return 0
	}
	if v >= float64(math.MaxInt32) {
		return math.MaxInt32
	}
	if v <= float64(math.MinInt32) {
		return math.MinInt32
	}
	return int32(math.Round(v))
}
