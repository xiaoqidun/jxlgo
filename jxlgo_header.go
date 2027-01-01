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
	"unicode/utf8"
)

// defaultOpsinInverseMatrix、defaultUp2Weights、defaultUp4Weights、defaultUp8Weights、nearestUp2Weights、nearestUp4Weights与nearestUp8Weights保存默认Opsin逆矩阵及标准与最近邻2倍、4倍、8倍上采样核权重表
var (
	defaultOpsinInverseMatrix = OpsinInverseMatrix{
		Matrix: [9]float32{
			11.031566901960783, -9.866943921568629, -0.16462299647058826,
			-3.254147380392157, 4.418770392156863, -0.16462299647058826,
			-3.6588512862745097, 2.7129230470588235, 1.9459282392156863,
		},
		OpsinBias: [3]float32{
			-0.0037930732552754493,
			-0.0037930732552754493,
			-0.0037930732552754493,
		},
		QuantBias: [3]float32{
			1.0 - 0.05465007330715401,
			1.0 - 0.07005449891748593,
			1.0 - 0.049935103337343655,
		},
		QuantBiasNumerator: 0.145,
	}

	defaultUp2Weights = [15]float32{
		-0.01716200, -0.03452303, -0.04022174, -0.02921014, -0.00624645,
		0.14111091, 0.28896755, 0.00278718, -0.01610267, 0.56661550,
		0.03777607, -0.01986694, -0.03144731, -0.01185068, -0.00213539,
	}

	defaultUp4Weights = [55]float32{
		-0.02419067, -0.03491987, -0.03693351, -0.03094285, -0.00529785,
		-0.01663432, -0.03556863, -0.03888905, -0.03516850, -0.00989469,
		0.23651958, 0.33392945, -0.01073543, -0.01313181, -0.03556694,
		0.13048175, 0.40103025, 0.03951150, -0.02077584, 0.46914198,
		-0.00209270, -0.01484589, -0.04064806, 0.18942530, 0.56279892,
		0.06674400, -0.02335494, -0.03551682, -0.00754830, -0.02267919,
		-0.02363578, 0.00315804, -0.03399098, -0.01359519, -0.00091653,
		-0.00335467, -0.01163294, -0.01610294, -0.00974088, -0.00191622,
		-0.01095446, -0.03198464, -0.04455121, -0.02799790, -0.00645912,
		0.06390599, 0.22963888, 0.00630981, -0.01897349, 0.67537268,
		0.08483369, -0.02534994, -0.02205197, -0.01667999, -0.00384443,
	}

	defaultUp8Weights = [210]float32{
		-0.02928613, -0.03706353, -0.03783812, -0.03324558, -0.00447632,
		-0.02519406, -0.03752601, -0.03901508, -0.03663285, -0.00646649,
		-0.02066407, -0.03838633, -0.04002101, -0.03900035, -0.00901973,
		-0.01626393, -0.03954148, -0.04046620, -0.03979621, -0.01224485,
		0.29895328, 0.35757708, -0.02447552, -0.01081748, -0.04314594,
		0.23903219, 0.41119301, -0.00573046, -0.01450239, -0.04246845,
		0.17567618, 0.45220643, 0.02287757, -0.01936783, -0.03583255,
		0.11572472, 0.47416733, 0.06284440, -0.02685066, 0.42720050,
		-0.02248939, -0.01155273, -0.04562755, 0.28689496, 0.49093869,
		-0.00007891, -0.01545926, -0.04562659, 0.21238920, 0.53980934,
		0.03369474, -0.02070211, -0.03866988, 0.14229550, 0.56593398,
		0.08045181, -0.02888298, -0.03680918, -0.00542229, -0.02920477,
		-0.02788574, -0.02118180, -0.03942402, -0.00775547, -0.02433614,
		-0.03193943, -0.02030828, -0.04044014, -0.01074016, -0.01930822,
		-0.03620399, -0.01974125, -0.03919545, -0.01456093, -0.00045072,
		-0.00360110, -0.01020207, -0.01231907, -0.00638988, -0.00071592,
		-0.00279122, -0.00957115, -0.01288327, -0.00730937, -0.00107783,
		-0.00210156, -0.00890705, -0.01317668, -0.00813895, -0.00153491,
		-0.02128481, -0.04173044, -0.04831487, -0.03293190, -0.00525260,
		-0.01720322, -0.04052736, -0.05045706, -0.03607317, -0.00738030,
		-0.01341764, -0.03965629, -0.05151616, -0.03814886, -0.01005819,
		0.18968273, 0.33063684, -0.01300105, -0.01372950, -0.04017465,
		0.13727832, 0.36402234, 0.01027890, -0.01832107, -0.03365072,
		0.08734506, 0.38194295, 0.04338228, -0.02525993, 0.56408126,
		0.00458352, -0.01648227, -0.04887868, 0.24585519, 0.62026135,
		0.04314807, -0.02213737, -0.04158014, 0.16637289, 0.65027023,
		0.09621636, -0.03101388, -0.04082742, -0.00904519, -0.02790922,
		-0.02117818, 0.00798662, -0.03995711, -0.01243427, -0.02231705,
		-0.02946266, 0.00992055, -0.03600283, -0.01684920, -0.00111684,
		-0.00411204, -0.01297130, -0.01723725, -0.01022545, -0.00165306,
		-0.00313110, -0.01218016, -0.01763266, -0.01125620, -0.00231663,
		-0.01374149, -0.03797620, -0.05142937, -0.03117307, -0.00581914,
		-0.01064003, -0.03608089, -0.05272168, -0.03375670, -0.00795586,
		0.09628104, 0.27129991, -0.00353779, -0.01734151, -0.03153981,
		0.05686230, 0.28500998, 0.02230594, -0.02374955, 0.68214326,
		0.05018048, -0.02320852, -0.04383616, 0.18459474, 0.71517975,
		0.10805613, -0.03263677, -0.03637639, -0.01394373, -0.02511203,
		-0.01728636, 0.05407331, -0.02867568, -0.01893131, -0.00240854,
		-0.00446511, -0.01636187, -0.02377053, -0.01522848, -0.00333334,
		-0.00819975, -0.02964169, -0.04499287, -0.02745350, -0.00612408,
		0.02727416, 0.19446600, 0.00159832, -0.02232473, 0.74982506,
		0.11452620, -0.03348048, -0.01605681, -0.02070339, -0.00458223,
	}
	nearestUp2Weights = [15]float32{9: 1}
	nearestUp4Weights = [55]float32{19: 1, 24: 1, 49: 1}
	nearestUp8Weights = [210]float32{39: 1, 44: 1, 49: 1, 54: 1, 119: 1, 124: 1, 129: 1, 174: 1, 179: 1, 204: 1}
)

// codestreamHeader 保存解析或待编码的JXL码流全局头信息、色彩编码、变换矩阵与ICC配置
type codestreamHeader struct {
	width         uint32
	height        uint32
	orientation   Orientation
	haveIntrSize  bool
	intrWidth     uint32
	intrHeight    uint32
	havePreview   bool
	preview       PreviewHeader
	haveAnimation bool
	animation     AnimationHeader
	bitDepth      BitDepth
	modular16Bit  bool
	extraChannels []ExtraChannelInfo
	xybEncoded    bool
	colorEncoding ColorEncoding
	toneMapping   ToneMapping
	opsinMatrix   OpsinInverseMatrix
	up2Weights    [15]float32
	up4Weights    [55]float32
	up8Weights    [210]float32
	hasCustomUp2  bool
	hasCustomUp4  bool
	hasCustomUp8  bool
	iccProfile    []byte
}

// aspectRatioWidth 根据高度与JXL标准宽高比编号推算图像宽度
// 入参: height 图像高度, ratio 标准宽高比枚举编号
// 返回: uint64 推算得到的图像宽度
func aspectRatioWidth(height, ratio uint32) uint64 {
	switch ratio {
	case 2:
		return (uint64(height) * 6) / 5
	case 3:
		return (uint64(height) * 4) / 3
	case 4:
		return (uint64(height) * 3) / 2
	case 5:
		return (uint64(height) * 16) / 9
	case 6:
		return (uint64(height) * 5) / 4
	case 7:
		return uint64(height) * 2
	default:
		return uint64(height)
	}
}

// readSizeHeader 从位流解析JXL尺寸头并返回非零宽高
// 入参: br 位流读取器
// 返回: uint32 图像宽度, uint32 图像高度, error 位流读取或宽高比越界错误
func readSizeHeader(br *bitReader) (uint32, uint32, error) {
	div8, err := br.readBool()
	if err != nil {
		return 0, 0, err
	}
	var height uint32
	if div8 {
		v, err := br.readBits(5)
		if err != nil {
			return 0, 0, err
		}
		height = 8 * (1 + uint32(v))
	} else {
		height, err = br.readU32(1, 9, 1, 13, 1, 18, 1, 30)
		if err != nil {
			return 0, 0, err
		}
	}
	ratioVal, err := br.readBits(3)
	if err != nil {
		return 0, 0, err
	}
	ratio := uint32(ratioVal)
	var width uint32
	if ratio != 0 {
		w64 := aspectRatioWidth(height, ratio)
		if w64 == 0 || w64 > (1<<30) {
			return 0, 0, formatErr("header", "aspect ratio width out of range")
		}
		width = uint32(w64)
	} else if div8 {
		v, err := br.readBits(5)
		if err != nil {
			return 0, 0, err
		}
		width = 8 * (1 + uint32(v))
	} else {
		width, err = br.readU32(1, 9, 1, 13, 1, 18, 1, 30)
		if err != nil {
			return 0, 0, err
		}
	}
	return width, height, nil
}

// writeSizeHeader 将图像宽高按紧凑或变长格式编码写入JXL尺寸头
// 入参: bw 位流写入器, width 图像宽度, height 图像高度
// 返回: error 零尺寸或写入越界错误
func writeSizeHeader(bw *bitWriter, width, height uint32) error {
	if width == 0 || height == 0 {
		return formatErr("header", "zero image dimension")
	}
	ratio := uint32(0)
	for r := uint32(1); r <= 7; r++ {
		if aspectRatioWidth(height, r) == uint64(width) {
			ratio = r
			break
		}
	}
	div8 := height%8 == 0 && height <= 256 && (ratio != 0 || (width%8 == 0 && width <= 256))
	bw.writeBool(div8)
	if div8 {
		bw.writeBits(uint64(height/8-1), 5)
	} else {
		if err := bw.writeU32(height, 1, 9, 1, 13, 1, 18, 1, 30); err != nil {
			return err
		}
	}
	bw.writeBits(uint64(ratio), 3)
	if ratio != 0 {
		return nil
	}
	if div8 {
		bw.writeBits(uint64(width/8-1), 5)
		return nil
	}
	return bw.writeU32(width, 1, 9, 1, 13, 1, 18, 1, 30)
}

// readPreviewHeader 从位流解析内嵌预览帧的宽高尺寸头
// 入参: br 位流读取器
// 返回: PreviewHeader 预览尺寸头, error 位流读取错误
func readPreviewHeader(br *bitReader) (PreviewHeader, error) {
	div8, err := br.readBool()
	if err != nil {
		return PreviewHeader{}, err
	}
	var height uint32
	if div8 {
		v, err := br.readU32(16, 0, 32, 0, 1, 5, 33, 9)
		if err != nil {
			return PreviewHeader{}, err
		}
		height = 8 * v
	} else {
		height, err = br.readU32(1, 6, 65, 8, 321, 10, 1345, 12)
		if err != nil {
			return PreviewHeader{}, err
		}
	}
	ratioVal, err := br.readBits(3)
	if err != nil {
		return PreviewHeader{}, err
	}
	ratio := uint32(ratioVal)
	var width uint32
	if ratio != 0 {
		width = uint32(aspectRatioWidth(height, ratio))
	} else if div8 {
		v, err := br.readU32(16, 0, 32, 0, 1, 5, 33, 9)
		if err != nil {
			return PreviewHeader{}, err
		}
		width = 8 * v
	} else {
		width, err = br.readU32(1, 6, 65, 8, 321, 10, 1345, 12)
		if err != nil {
			return PreviewHeader{}, err
		}
	}
	if width == 0 || height == 0 {
		return PreviewHeader{}, formatErr("header", "invalid preview dimensions")
	}
	return PreviewHeader{Width: width, Height: height}, nil
}

// writePreviewHeader 将预览帧尺寸头编码写入位流
// 入参: bw 位流写入器, p 预览尺寸头
// 返回: error 尺寸非法或写入越界错误
func writePreviewHeader(bw *bitWriter, p PreviewHeader) error {
	if p.Width == 0 || p.Height == 0 {
		return formatErr("header", "invalid preview dimensions")
	}
	ratio := uint64(0)
	for r := uint32(1); r <= 7; r++ {
		if aspectRatioWidth(p.Height, r) == uint64(p.Width) {
			ratio = uint64(r)
			break
		}
	}
	canDiv8 := p.Height%8 == 0 && p.Height <= 4352 && (ratio != 0 || (p.Width%8 == 0 && p.Width <= 4352))
	bw.writeBool(canDiv8)
	if canDiv8 {
		if err := bw.writeU32(p.Height/8, 16, 0, 32, 0, 1, 5, 33, 9); err != nil {
			return err
		}
	} else {
		if err := bw.writeU32(p.Height, 1, 6, 65, 8, 321, 10, 1345, 12); err != nil {
			return err
		}
	}
	bw.writeBits(ratio, 3)
	if ratio != 0 {
		return nil
	}
	if canDiv8 {
		return bw.writeU32(p.Width/8, 16, 0, 32, 0, 1, 5, 33, 9)
	}
	return bw.writeU32(p.Width, 1, 6, 65, 8, 321, 10, 1345, 12)
}

// readAnimationHeader 从位流解析动画时间基、循环次数及时间码标志
// 入参: br 位流读取器
// 返回: AnimationHeader 动画头配置, error 位流读取错误
func readAnimationHeader(br *bitReader) (AnimationHeader, error) {
	tpsNum, err := br.readU32(100, 0, 1000, 0, 1, 10, 1, 30)
	if err != nil {
		return AnimationHeader{}, err
	}
	tpsDen, err := br.readU32(1, 0, 1001, 0, 1, 8, 1, 10)
	if err != nil {
		return AnimationHeader{}, err
	}
	numLoops, err := br.readU32(0, 0, 0, 3, 0, 16, 0, 32)
	if err != nil {
		return AnimationHeader{}, err
	}
	haveTC, err := br.readBool()
	if err != nil {
		return AnimationHeader{}, err
	}
	return AnimationHeader{
		TPSNumerator:   tpsNum,
		TPSDenominator: tpsDen,
		NumLoops:       numLoops,
		HaveTimecodes:  haveTC,
	}, nil
}

// writeAnimationHeader 将动画头配置编码写入位流
// 入参: bw 位流写入器, a 动画头配置
// 返回: error 写入越界错误
func writeAnimationHeader(bw *bitWriter, a AnimationHeader) error {
	if a.TPSNumerator == 0 {
		a.TPSNumerator = 1000
	}
	if a.TPSDenominator == 0 {
		a.TPSDenominator = 1
	}
	if err := bw.writeU32(a.TPSNumerator, 100, 0, 1000, 0, 1, 10, 1, 30); err != nil {
		return err
	}
	if err := bw.writeU32(a.TPSDenominator, 1, 0, 1001, 0, 1, 8, 1, 10); err != nil {
		return err
	}
	if err := bw.writeU32(a.NumLoops, 0, 0, 0, 3, 0, 16, 0, 32); err != nil {
		return err
	}
	bw.writeBool(a.HaveTimecodes)
	return nil
}

// readBitDepth 从位流解析整型或浮点样本位深配置并校验合法范围
// 入参: br 位流读取器
// 返回: BitDepth 位深配置, error 位流读取或非法位深错误
func readBitDepth(br *bitReader) (BitDepth, error) {
	floatSample, err := br.readBool()
	if err != nil {
		return BitDepth{}, err
	}
	if !floatSample {
		bps, err := br.readU32(8, 0, 10, 0, 12, 0, 1, 6)
		if err != nil {
			return BitDepth{}, err
		}
		if bps > 31 {
			return BitDepth{}, formatErrf("header", "invalid integer bits_per_sample %d", bps)
		}
		return BitDepth{FloatSample: false, BitsPerSample: bps}, nil
	}
	bps, err := br.readU32(32, 0, 16, 0, 24, 0, 1, 6)
	if err != nil {
		return BitDepth{}, err
	}
	expVal, err := br.readBits(4)
	if err != nil {
		return BitDepth{}, err
	}
	expBits := 1 + uint32(expVal)
	if bps < 5 || bps > 32 || expBits < 2 || expBits > 8 {
		return BitDepth{}, formatErrf("header", "invalid float bit depth %d exp %d", bps, expBits)
	}
	mantBits := int(bps) - int(expBits) - 1
	if mantBits < 2 || mantBits > 23 {
		return BitDepth{}, formatErrf("header", "invalid float mantissa bits %d", mantBits)
	}
	return BitDepth{FloatSample: true, BitsPerSample: bps, ExpBits: expBits}, nil
}

// writeBitDepth 将样本位深配置编码写入位流
// 入参: bw 位流写入器, bd 位深配置
// 返回: error 写入越界错误
func writeBitDepth(bw *bitWriter, bd BitDepth) error {
	if bd.BitsPerSample == 0 {
		bd.BitsPerSample = 8
	}
	if !bd.FloatSample {
		if bd.BitsPerSample > 31 {
			return formatErrf("header", "invalid integer bits_per_sample %d", bd.BitsPerSample)
		}
		bw.writeBool(false)
		return bw.writeU32(bd.BitsPerSample, 8, 0, 10, 0, 12, 0, 1, 6)
	}
	if bd.BitsPerSample < 5 || bd.BitsPerSample > 32 || bd.ExpBits < 2 || bd.ExpBits > 8 {
		return formatErrf("header", "invalid float bit depth %d exp %d", bd.BitsPerSample, bd.ExpBits)
	}
	mantBits := int(bd.BitsPerSample) - int(bd.ExpBits) - 1
	if mantBits < 2 || mantBits > 23 {
		return formatErrf("header", "invalid float mantissa bits %d", mantBits)
	}
	bw.writeBool(true)
	if err := bw.writeU32(bd.BitsPerSample, 32, 0, 16, 0, 24, 0, 1, 6); err != nil {
		return err
	}
	bw.writeBits(uint64(bd.ExpBits-1), 4)
	return nil
}

// readExtraChannelInfo 从位流解析单个扩展通道的类型、位深、下采样、名称及专属属性
// 入参: br 位流读取器
// 返回: ExtraChannelInfo 扩展通道描述信息, error 位流读取或格式错误
func readExtraChannelInfo(br *bitReader) (ExtraChannelInfo, error) {
	dAlpha, err := br.readBool()
	if err != nil {
		return ExtraChannelInfo{}, err
	}
	if dAlpha {
		return ExtraChannelInfo{
			Type:     ExtraChannelAlpha,
			BitDepth: BitDepth{BitsPerSample: 8},
		}, nil
	}
	tVal, err := br.readEnum()
	if err != nil {
		return ExtraChannelInfo{}, err
	}
	bd, err := readBitDepth(br)
	if err != nil {
		return ExtraChannelInfo{}, err
	}
	dimShift, err := br.readU32(0, 0, 3, 0, 4, 0, 1, 3)
	if err != nil {
		return ExtraChannelInfo{}, err
	}
	if dimShift > 3 {
		return ExtraChannelInfo{}, formatErrf("header", "invalid extra channel dim_shift %d", dimShift)
	}
	nameLen, err := br.readU32(0, 0, 0, 4, 16, 5, 48, 10)
	if err != nil {
		return ExtraChannelInfo{}, err
	}
	var name string
	if nameLen > 0 {
		nb := make([]byte, nameLen)
		for i := range nb {
			v, err := br.readBits(8)
			if err != nil {
				return ExtraChannelInfo{}, err
			}
			nb[i] = byte(v)
		}
		if !utf8.Valid(nb) {
			return ExtraChannelInfo{}, formatErr("header", "invalid UTF-8 extra channel name")
		}
		name = string(nb)
	}
	ec := ExtraChannelInfo{
		Type:     ExtraChannelType(tVal),
		BitDepth: bd,
		DimShift: dimShift,
		Name:     name,
	}
	if ec.Type == ExtraChannelNonOptional {
		return ExtraChannelInfo{}, unsupportedErr("header", "non-optional extra channel")
	}
	if (tVal >= 7 && tVal <= 14) || tVal > 16 {
		return ExtraChannelInfo{}, formatErrf("header", "invalid extra channel type %d", tVal)
	}
	if ec.Type == ExtraChannelAlpha {
		ec.AlphaAssociated, err = br.readBool()
		if err != nil {
			return ExtraChannelInfo{}, err
		}
	}
	if ec.Type == ExtraChannelSpotColor {
		for i := range 4 {
			ec.SpotColor[i], err = br.readF16()
			if err != nil {
				return ExtraChannelInfo{}, err
			}
		}
	}
	if ec.Type == ExtraChannelCFA {
		ec.CFAChannel, err = br.readU32(1, 0, 0, 2, 3, 4, 19, 8)
		if err != nil {
			return ExtraChannelInfo{}, err
		}
	}
	return ec, nil
}

// writeExtraChannelInfo 将单个扩展通道描述信息编码写入位流
// 入参: bw 位流写入器, ec 扩展通道描述信息
// 返回: error 写入越界错误
func writeExtraChannelInfo(bw *bitWriter, ec ExtraChannelInfo) error {
	tVal := uint32(ec.Type)
	if tVal == uint32(ExtraChannelNonOptional) || (tVal >= 7 && tVal <= 14) || tVal > 16 {
		return unsupportedErr("header", "unsupported extra channel type")
	}
	if !utf8.ValidString(ec.Name) {
		return formatErr("header", "extra channel name is not valid UTF-8")
	}
	if ec.BitDepth.BitsPerSample == 0 {
		ec.BitDepth.BitsPerSample = 8
	}
	isDefaultAlpha := ec.Type == ExtraChannelAlpha &&
		!ec.BitDepth.FloatSample && ec.BitDepth.BitsPerSample == 8 &&
		ec.DimShift == 0 && ec.Name == "" && !ec.AlphaAssociated
	bw.writeBool(isDefaultAlpha)
	if isDefaultAlpha {
		return nil
	}
	if err := bw.writeEnum(uint32(ec.Type)); err != nil {
		return err
	}
	if err := writeBitDepth(bw, ec.BitDepth); err != nil {
		return err
	}
	if ec.DimShift > 3 {
		return formatErrf("header", "invalid extra channel dim_shift %d", ec.DimShift)
	}
	if err := bw.writeU32(ec.DimShift, 0, 0, 3, 0, 4, 0, 1, 3); err != nil {
		return err
	}
	if err := bw.writeU32(uint32(len(ec.Name)), 0, 0, 0, 4, 16, 5, 48, 10); err != nil {
		return err
	}
	for i := range len(ec.Name) {
		bw.writeBits(uint64(ec.Name[i]), 8)
	}
	if ec.Type == ExtraChannelAlpha {
		bw.writeBool(ec.AlphaAssociated)
	}
	if ec.Type == ExtraChannelSpotColor {
		for i := range 4 {
			if err := validateF16(ec.SpotColor[i]); err != nil {
				return formatErr("header", "invalid spot color parameter")
			}
			bw.writeF16(ec.SpotColor[i])
		}
	}
	if ec.Type == ExtraChannelCFA {
		if err := bw.writeU32(ec.CFAChannel, 1, 0, 0, 2, 3, 4, 19, 8); err != nil {
			return err
		}
	}
	return nil
}

// readCustomXY 从位流读取自定义CIE xy色度坐标
// 入参: br 位流读取器
// 返回: XYChromaticity 色度坐标, error 位流读取错误
func readCustomXY(br *bitReader) (XYChromaticity, error) {
	ux, err := br.readU32(0, 19, 524288, 19, 1048576, 20, 2097152, 21)
	if err != nil {
		return XYChromaticity{}, err
	}
	uy, err := br.readU32(0, 19, 524288, 19, 1048576, 20, 2097152, 21)
	if err != nil {
		return XYChromaticity{}, err
	}
	return XYChromaticity{
		X: float64(unpackSigned(ux)) * 1e-6,
		Y: float64(unpackSigned(uy)) * 1e-6,
	}, nil
}

// writeCustomXY 将自定义CIE xy色度坐标按1e-6精度定点化后写入位流
// 入参: bw 位流写入器, xy 色度坐标
// 返回: error 坐标非法或写入越界错误
func writeCustomXY(bw *bitWriter, xy XYChromaticity) error {
	if math.IsNaN(xy.X) || math.IsInf(xy.X, 0) || math.IsNaN(xy.Y) || math.IsInf(xy.Y, 0) ||
		xy.X < -2.0 || xy.X > 2.0 || xy.Y < -2.0 || xy.Y > 2.0 {
		return formatErr("header", "custom chromaticity out of range")
	}
	ux := packSigned(int32(math.Round(xy.X * 1e6)))
	uy := packSigned(int32(math.Round(xy.Y * 1e6)))
	if err := bw.writeU32(ux, 0, 19, 524288, 19, 1048576, 20, 2097152, 21); err != nil {
		return err
	}
	return bw.writeU32(uy, 0, 19, 524288, 19, 1048576, 20, 2097152, 21)
}

// readColorEncoding 从位流解析色彩空间、白点、原色、传递函数、伽马及渲染意图配置
// 入参: br 位流读取器
// 返回: ColorEncoding 色彩编码配置, error 位流读取错误
func readColorEncoding(br *bitReader) (ColorEncoding, error) {
	ce := ColorEncoding{
		ColorSpace:       ColorSpaceRGB,
		WhitePoint:       WhitePointD65,
		Primaries:        PrimariesSRGB,
		TransferFunction: TransferSRGB,
		RenderingIntent:  IntentRelative,
	}
	allDefault, err := br.readBool()
	if err != nil {
		return ce, err
	}
	if allDefault {
		return ce, nil
	}
	ce.WantICC, err = br.readBool()
	if err != nil {
		return ce, err
	}
	cs, err := br.readEnum()
	if err != nil {
		return ce, err
	}
	ce.ColorSpace = ColorSpace(cs)
	switch ce.ColorSpace {
	case ColorSpaceRGB, ColorSpaceGray, ColorSpaceXYB, ColorSpaceUnknown:
	default:
		return ce, formatErrf("header", "invalid colour space %d", cs)
	}
	useDesc := !ce.WantICC
	if useDesc && ce.ColorSpace == ColorSpaceUnknown {
		return ce, formatErr("header", "unknown colour space requires ICC profile")
	}
	notXYB := ce.ColorSpace != ColorSpaceXYB
	if useDesc && notXYB {
		wp, err := br.readEnum()
		if err != nil {
			return ce, err
		}
		ce.WhitePoint = WhitePoint(wp)
		switch ce.WhitePoint {
		case WhitePointD65, WhitePointCustom, WhitePointE, WhitePointDCI:
		default:
			return ce, formatErrf("header", "invalid white point %d", wp)
		}
		if ce.WhitePoint == WhitePointCustom {
			ce.CustomWhite, err = readCustomXY(br)
			if err != nil {
				return ce, err
			}
		}
		if ce.ColorSpace != ColorSpaceGray {
			pr, err := br.readEnum()
			if err != nil {
				return ce, err
			}
			ce.Primaries = Primaries(pr)
			switch ce.Primaries {
			case PrimariesSRGB, PrimariesCustom, PrimariesBT2100, PrimariesP3:
			default:
				return ce, formatErrf("header", "invalid primaries %d", pr)
			}
			if ce.Primaries == PrimariesCustom {
				ce.CustomRed, err = readCustomXY(br)
				if err != nil {
					return ce, err
				}
				ce.CustomGreen, err = readCustomXY(br)
				if err != nil {
					return ce, err
				}
				ce.CustomBlue, err = readCustomXY(br)
				if err != nil {
					return ce, err
				}
			}
		}
	}
	if useDesc {
		if notXYB {
			ce.HaveGamma, err = br.readBool()
			if err != nil {
				return ce, err
			}
			if ce.HaveGamma {
				g, err := br.readBits(24)
				if err != nil {
					return ce, err
				}
				if g*8192 < 10000000 || g > 10000000 {
					return ce, formatErrf("header", "invalid gamma %d", g)
				}
				ce.Gamma = float64(g) * 1e-7
			} else {
				tf, err := br.readEnum()
				if err != nil {
					return ce, err
				}
				ce.TransferFunction = TransferFunction(tf)
				switch ce.TransferFunction {
				case Transfer709, TransferLinear, TransferSRGB, TransferPQ, TransferDCI, TransferHLG:
				default:
					return ce, formatErrf("header", "invalid transfer function %d", tf)
				}
			}
		} else {
			ce.HaveGamma = true
			ce.Gamma = 1.0 / 3.0
		}
		ri, err := br.readEnum()
		if err != nil {
			return ce, err
		}
		ce.RenderingIntent = RenderingIntent(ri)
		switch ce.RenderingIntent {
		case IntentPerceptual, IntentRelative, IntentSaturation, IntentAbsolute:
		default:
			return ce, formatErrf("header", "invalid rendering intent %d", ri)
		}
	}
	return ce, nil
}

// writeColorEncoding 将色彩编码配置按默认省略或完整枚举形式写入位流
// 入参: bw 位流写入器, ce 色彩编码配置
// 返回: error 枚举非法或写入越界错误
func writeColorEncoding(bw *bitWriter, ce ColorEncoding) error {
	switch ce.ColorSpace {
	case ColorSpaceRGB, ColorSpaceGray, ColorSpaceXYB, ColorSpaceUnknown:
	default:
		return formatErrf("header", "invalid colour space %d", ce.ColorSpace)
	}
	if ce.WhitePoint == 0 {
		ce.WhitePoint = WhitePointD65
	}
	if ce.Primaries == 0 {
		ce.Primaries = PrimariesSRGB
	}
	if ce.TransferFunction == 0 && !ce.HaveGamma {
		ce.TransferFunction = TransferSRGB
	}
	if !ce.WantICC {
		if ce.ColorSpace == ColorSpaceUnknown {
			return formatErr("header", "unknown colour space requires ICC profile")
		}
		switch ce.RenderingIntent {
		case IntentPerceptual, IntentRelative, IntentSaturation, IntentAbsolute:
		default:
			return formatErrf("header", "invalid rendering intent %d", ce.RenderingIntent)
		}
		if ce.ColorSpace != ColorSpaceXYB {
			switch ce.WhitePoint {
			case WhitePointD65, WhitePointCustom, WhitePointE, WhitePointDCI:
			default:
				return formatErrf("header", "invalid white point %d", ce.WhitePoint)
			}
			if ce.ColorSpace != ColorSpaceGray {
				switch ce.Primaries {
				case PrimariesSRGB, PrimariesCustom, PrimariesBT2100, PrimariesP3:
				default:
					return formatErrf("header", "invalid primaries %d", ce.Primaries)
				}
			}
			if !ce.HaveGamma {
				switch ce.TransferFunction {
				case Transfer709, TransferLinear, TransferSRGB, TransferPQ, TransferDCI, TransferHLG:
				default:
					return formatErrf("header", "invalid transfer function %d", ce.TransferFunction)
				}
			}
		}
	}
	isDefault := !ce.WantICC &&
		ce.ColorSpace == ColorSpaceRGB &&
		ce.WhitePoint == WhitePointD65 &&
		ce.Primaries == PrimariesSRGB &&
		!ce.HaveGamma &&
		ce.TransferFunction == TransferSRGB &&
		ce.RenderingIntent == IntentRelative
	bw.writeBool(isDefault)
	if isDefault {
		return nil
	}
	bw.writeBool(ce.WantICC)
	if err := bw.writeEnum(uint32(ce.ColorSpace)); err != nil {
		return err
	}
	if ce.WantICC {
		return nil
	}
	if ce.ColorSpace != ColorSpaceXYB {
		if err := bw.writeEnum(uint32(ce.WhitePoint)); err != nil {
			return err
		}
		if ce.WhitePoint == WhitePointCustom {
			if err := writeCustomXY(bw, ce.CustomWhite); err != nil {
				return err
			}
		}
		if ce.ColorSpace != ColorSpaceGray {
			if err := bw.writeEnum(uint32(ce.Primaries)); err != nil {
				return err
			}
			if ce.Primaries == PrimariesCustom {
				if err := writeCustomXY(bw, ce.CustomRed); err != nil {
					return err
				}
				if err := writeCustomXY(bw, ce.CustomGreen); err != nil {
					return err
				}
				if err := writeCustomXY(bw, ce.CustomBlue); err != nil {
					return err
				}
			}
		}
		bw.writeBool(ce.HaveGamma)
		if ce.HaveGamma {
			gf := math.Round(ce.Gamma * 1e7)
			if math.IsNaN(gf) || math.IsInf(gf, 0) || gf < 1221 || gf > 10000000 {
				return formatErrf("header", "invalid gamma %v", ce.Gamma)
			}
			bw.writeBits(uint64(gf), 24)
		} else {
			if err := bw.writeEnum(uint32(ce.TransferFunction)); err != nil {
				return err
			}
		}
	}
	return bw.writeEnum(uint32(ce.RenderingIntent))
}

// readToneMapping 从位流解析HDR色调映射目标亮度与参考参数
// 入参: br 位流读取器
// 返回: ToneMapping 色调映射配置, error 位流读取错误
func readToneMapping(br *bitReader) (ToneMapping, error) {
	tm := ToneMapping{
		IntensityTarget: 255.0,
		MinNits:         0.0,
		RelativeToMax:   false,
		LinearBelow:     0.0,
	}
	allDefault, err := br.readBool()
	if err != nil {
		return tm, err
	}
	if allDefault {
		return tm, nil
	}
	tm.IntensityTarget, err = br.readF16()
	if err != nil {
		return tm, err
	}
	tm.MinNits, err = br.readF16()
	if err != nil {
		return tm, err
	}
	tm.RelativeToMax, err = br.readBool()
	if err != nil {
		return tm, err
	}
	tm.LinearBelow, err = br.readF16()
	if err != nil {
		return tm, err
	}
	if tm.IntensityTarget <= 0 || tm.MinNits < 0 || tm.MinNits > tm.IntensityTarget || tm.LinearBelow < 0 || (tm.RelativeToMax && tm.LinearBelow > 1.0) {
		return tm, formatErr("header", "invalid tone mapping parameters")
	}
	return tm, nil
}

// writeToneMapping 将色调映射配置写入位流，全为默认值时仅写入单比特标志
// 入参: bw 位流写入器, tm 色调映射配置
// 返回: error 色调映射参数非法时返回错误
func writeToneMapping(bw *bitWriter, tm ToneMapping) error {
	if tm.IntensityTarget == 0 {
		tm.IntensityTarget = 255.0
	}
	if err := validateF16(tm.IntensityTarget); err != nil {
		return formatErr("header", "invalid tone mapping parameters")
	}
	if err := validateF16(tm.MinNits); err != nil {
		return formatErr("header", "invalid tone mapping parameters")
	}
	if err := validateF16(tm.LinearBelow); err != nil {
		return formatErr("header", "invalid tone mapping parameters")
	}
	if tm.IntensityTarget <= 0 || f16ToF32(f32ToF16(tm.IntensityTarget)) <= 0 || tm.MinNits < 0 || tm.MinNits > tm.IntensityTarget ||
		tm.LinearBelow < 0 || (tm.RelativeToMax && tm.LinearBelow > 1.0) {
		return formatErr("header", "invalid tone mapping parameters")
	}
	isDefault := tm.IntensityTarget == 255.0 && tm.MinNits == 0 && !tm.RelativeToMax && tm.LinearBelow == 0
	bw.writeBool(isDefault)
	if isDefault {
		return nil
	}
	bw.writeF16(tm.IntensityTarget)
	bw.writeF16(tm.MinNits)
	bw.writeBool(tm.RelativeToMax)
	bw.writeF16(tm.LinearBelow)
	return nil
}

// readOpsinInverseMatrix 从位流解析XYB Opsin逆矩阵、Opsin偏置与量化偏置参数
// 入参: br 位流读取器
// 返回: OpsinInverseMatrix Opsin逆矩阵参数, error 位流读取错误
func readOpsinInverseMatrix(br *bitReader) (OpsinInverseMatrix, error) {
	om := defaultOpsinInverseMatrix
	allDefault, err := br.readBool()
	if err != nil {
		return om, err
	}
	if allDefault {
		return om, nil
	}
	for i := range 9 {
		om.Matrix[i], err = br.readF16()
		if err != nil {
			return om, err
		}
	}
	for i := range 3 {
		om.OpsinBias[i], err = br.readF16()
		if err != nil {
			return om, err
		}
	}
	for i := range 3 {
		om.QuantBias[i], err = br.readF16()
		if err != nil {
			return om, err
		}
	}
	om.QuantBiasNumerator, err = br.readF16()
	if err != nil {
		return om, err
	}
	return om, nil
}

// readExtensions 读取并跳过码流头或帧头中的规范扩展位段
// 入参: br 位流读取器
// 返回: error 长度溢出或位流读取错误
func readExtensions(br *bitReader) error {
	ext, err := br.readU64()
	if err != nil {
		return err
	}
	if ext == 0 {
		return nil
	}
	n := bits.OnesCount64(ext)
	var totalBits uint64
	for range n {
		eb, err := br.readU64()
		if err != nil {
			return err
		}
		if totalBits+eb < totalBits {
			return formatErr("header", "extension bit length overflow")
		}
		totalBits += eb
	}
	return br.skipBits(totalBits)
}

// readCodestreamHeader 校验签名并从位流完整解析JXL码流头、变换参数及内嵌ICC配置
// 入参: br 位流读取器, limits 解码资源限制
// 返回: *codestreamHeader 解析得到的码流头指针, error 签名无效、超限或读取错误
func readCodestreamHeader(br *bitReader, limits Limits) (*codestreamHeader, error) {
	return readCodestreamHeaderCtx(context.Background(), br, limits)
}

// readCodestreamHeaderCtx 在上下文取消与资源限制下校验签名并解析JXL码流头、变换参数及内嵌ICC配置
// 入参: ctx 用于取消控制的上下文, br 位流读取器, limits 解码资源限制
// 返回: *codestreamHeader 解析得到的码流头指针, error 取消、签名无效、超限或读取错误
func readCodestreamHeaderCtx(ctx context.Context, br *bitReader, limits Limits) (*codestreamHeader, error) {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	sig, err := br.readBits(16)
	if err != nil {
		return nil, err
	}
	if sig != 0x0aff {
		return nil, formatErr("header", "invalid JXL codestream signature")
	}
	w, h, err := readSizeHeader(br)
	if err != nil {
		return nil, err
	}
	if uint64(w)*uint64(h) > uint64(1)<<40 {
		return nil, formatErr("header", "image dimensions exceed level 10 limit")
	}
	if err := checkLimitsPixels(limits, uint64(w), uint64(h)); err != nil {
		return nil, err
	}
	hdr := &codestreamHeader{
		width:         w,
		height:        h,
		orientation:   OrientationIdentity,
		bitDepth:      BitDepth{BitsPerSample: 8},
		modular16Bit:  true,
		xybEncoded:    true,
		colorEncoding: defaultColorEncoding(false),
		toneMapping:   ToneMapping{IntensityTarget: 255.0},
		opsinMatrix:   defaultOpsinInverseMatrix,
		up2Weights:    defaultUp2Weights,
		up4Weights:    defaultUp4Weights,
		up8Weights:    defaultUp8Weights,
	}
	allDefault, err := br.readBool()
	if err != nil {
		return nil, err
	}
	if !allDefault {
		extraFields, err := br.readBool()
		if err != nil {
			return nil, err
		}
		if extraFields {
			ori, err := br.readBits(3)
			if err != nil {
				return nil, err
			}
			hdr.orientation = Orientation(1 + ori)
			hdr.haveIntrSize, err = br.readBool()
			if err != nil {
				return nil, err
			}
			if hdr.haveIntrSize {
				hdr.intrWidth, hdr.intrHeight, err = readSizeHeader(br)
				if err != nil {
					return nil, err
				}
				if uint64(hdr.intrWidth) > 1<<30 || uint64(hdr.intrHeight) > 1<<30 || uint64(hdr.intrWidth)*uint64(hdr.intrHeight) > 1<<40 {
					return nil, formatErr("header", "intrinsic dimensions exceed Level 10 limits")
				}
			}
			hdr.havePreview, err = br.readBool()
			if err != nil {
				return nil, err
			}
			if hdr.havePreview {
				hdr.preview, err = readPreviewHeader(br)
				if err != nil {
					return nil, err
				}
				if err := checkLimitsPixels(limits, uint64(hdr.preview.Width), uint64(hdr.preview.Height)); err != nil {
					return nil, err
				}
			}
			hdr.haveAnimation, err = br.readBool()
			if err != nil {
				return nil, err
			}
			if hdr.haveAnimation {
				hdr.animation, err = readAnimationHeader(br)
				if err != nil {
					return nil, err
				}
			}
		}
		hdr.bitDepth, err = readBitDepth(br)
		if err != nil {
			return nil, err
		}
		hdr.modular16Bit, err = br.readBool()
		if err != nil {
			return nil, err
		}
		numExtra, err := br.readU32(0, 0, 1, 0, 2, 4, 1, 12)
		if err != nil {
			return nil, err
		}
		if numExtra > 256 {
			return nil, formatErrf("header", "extra channel count %d exceeds level 10 limit", numExtra)
		}
		if numExtra > 0 {
			hdr.extraChannels = make([]ExtraChannelInfo, numExtra)
			for i := range numExtra {
				hdr.extraChannels[i], err = readExtraChannelInfo(br)
				if err != nil {
					return nil, err
				}
			}
		}
		hdr.xybEncoded, err = br.readBool()
		if err != nil {
			return nil, err
		}
		hdr.colorEncoding, err = readColorEncoding(br)
		if err != nil {
			return nil, err
		}
		if extraFields {
			hdr.toneMapping, err = readToneMapping(br)
			if err != nil {
				return nil, err
			}
		}
		if err := readExtensions(br); err != nil {
			return nil, err
		}
	}
	defaultM, err := br.readBool()
	if err != nil {
		return nil, err
	}
	if !defaultM {
		if hdr.xybEncoded {
			hdr.opsinMatrix, err = readOpsinInverseMatrix(br)
			if err != nil {
				return nil, err
			}
		}
		cwMask, err := br.readBits(3)
		if err != nil {
			return nil, err
		}
		if cwMask&1 != 0 {
			hdr.hasCustomUp2 = true
			for i := range 15 {
				hdr.up2Weights[i], err = br.readF16()
				if err != nil {
					return nil, err
				}
			}
		}
		if cwMask&2 != 0 {
			hdr.hasCustomUp4 = true
			for i := range 55 {
				hdr.up4Weights[i], err = br.readF16()
				if err != nil {
					return nil, err
				}
			}
		}
		if cwMask&4 != 0 {
			hdr.hasCustomUp8 = true
			for i := range 210 {
				hdr.up8Weights[i], err = br.readF16()
				if err != nil {
					return nil, err
				}
			}
		}
	}
	if hdr.colorEncoding.WantICC {
		icc, err := decodeICCProfileCtx(ctx, br, limits)
		if err != nil {
			return nil, err
		}
		hdr.iccProfile = icc
	}
	return hdr, nil
}

// roundtripOpsinMatrixF16 将自定义Opsin逆矩阵及其偏置参数按JXL半精度F16舍入以保证编解码一致
// 入参: om 原始Opsin逆矩阵参数
// 返回: OpsinInverseMatrix 经F16往返舍入后的Opsin逆矩阵参数
func roundtripOpsinMatrixF16(om OpsinInverseMatrix) OpsinInverseMatrix {
	if om == (OpsinInverseMatrix{}) || om == defaultOpsinInverseMatrix {
		return defaultOpsinInverseMatrix
	}
	for i := range 9 {
		om.Matrix[i] = f16ToF32(f32ToF16(om.Matrix[i]))
	}
	for i := range 3 {
		om.OpsinBias[i] = f16ToF32(f32ToF16(om.OpsinBias[i]))
		om.QuantBias[i] = f16ToF32(f32ToF16(om.QuantBias[i]))
	}
	om.QuantBiasNumerator = f16ToF32(f32ToF16(om.QuantBiasNumerator))
	return om
}

// writeOpsinInverseMatrix 将Opsin逆矩阵参数以半精度浮点格式写入位流
// 入参: bw 位流写入器, om Opsin逆矩阵参数
// 返回: error 含非法或越界半精度参数时返回错误
func writeOpsinInverseMatrix(bw *bitWriter, om OpsinInverseMatrix) error {
	isDefault := om == defaultOpsinInverseMatrix
	if isDefault {
		bw.writeBool(true)
		return nil
	}
	for i := range 9 {
		if err := validateF16(om.Matrix[i]); err != nil {
			return formatErr("header", "invalid opsin inverse matrix")
		}
	}
	for i := range 3 {
		if err := validateF16(om.OpsinBias[i]); err != nil {
			return formatErr("header", "invalid opsin bias")
		}
		if err := validateF16(om.QuantBias[i]); err != nil {
			return formatErr("header", "invalid quant bias")
		}
	}
	if err := validateF16(om.QuantBiasNumerator); err != nil {
		return formatErr("header", "invalid quant bias numerator")
	}
	omRT := roundtripOpsinMatrixF16(om)
	var m mat3
	for i := range 9 {
		m[i] = float64(omRT.Matrix[i])
	}
	if _, ok := mat3Inv(m); !ok {
		return formatErr("header", "singular opsin inverse matrix")
	}
	bw.writeBool(false)
	for i := range 9 {
		bw.writeF16(om.Matrix[i])
	}
	for i := range 3 {
		bw.writeF16(om.OpsinBias[i])
	}
	for i := range 3 {
		bw.writeF16(om.QuantBias[i])
	}
	bw.writeF16(om.QuantBiasNumerator)
	return nil
}

// writeCodestreamHeader 将JXL码流签名、图像元数据、自定义变换矩阵及ICC配置写入位流
// 入参: bw 位流写入器, hdr 待编码的码流头指针
// 返回: error 编码或写入错误
func writeCodestreamHeader(bw *bitWriter, hdr *codestreamHeader) error {
	bw.writeBits(0x0aff, 16)
	if err := writeSizeHeader(bw, hdr.width, hdr.height); err != nil {
		return err
	}
	ori := hdr.orientation
	if ori == 0 {
		ori = OrientationIdentity
	}
	tm := hdr.toneMapping
	if tm.IntensityTarget == 0 {
		tm.IntensityTarget = 255.0
	}
	defaultTM := tm.IntensityTarget == 255.0 && tm.MinNits == 0 && !tm.RelativeToMax && tm.LinearBelow == 0
	extraFields := ori != OrientationIdentity || hdr.haveIntrSize || hdr.havePreview || hdr.haveAnimation || !defaultTM
	ce := hdr.colorEncoding
	if len(hdr.iccProfile) > 0 {
		ce.WantICC = true
	}
	defaultCE := !ce.WantICC &&
		ce.ColorSpace == ColorSpaceRGB &&
		(ce.WhitePoint == 0 || ce.WhitePoint == WhitePointD65) &&
		(ce.Primaries == 0 || ce.Primaries == PrimariesSRGB) &&
		!ce.HaveGamma &&
		(ce.TransferFunction == 0 || ce.TransferFunction == TransferSRGB) &&
		ce.RenderingIntent == IntentRelative
	bd := hdr.bitDepth
	if bd.BitsPerSample == 0 {
		bd.BitsPerSample = 8
	}
	allDefault := !extraFields &&
		!bd.FloatSample && bd.BitsPerSample == 8 &&
		hdr.modular16Bit &&
		len(hdr.extraChannels) == 0 &&
		hdr.xybEncoded &&
		defaultCE
	bw.writeBool(allDefault)
	if !allDefault {
		bw.writeBool(extraFields)
		if extraFields {
			if ori > OrientationRotate90CCW {
				return formatErrf("header", "invalid orientation %d", ori)
			}
			bw.writeBits(uint64(ori-1), 3)
			bw.writeBool(hdr.haveIntrSize)
			if hdr.haveIntrSize {
				if err := writeSizeHeader(bw, hdr.intrWidth, hdr.intrHeight); err != nil {
					return err
				}
			}
			bw.writeBool(hdr.havePreview)
			if hdr.havePreview {
				if err := writePreviewHeader(bw, hdr.preview); err != nil {
					return err
				}
			}
			bw.writeBool(hdr.haveAnimation)
			if hdr.haveAnimation {
				if err := writeAnimationHeader(bw, hdr.animation); err != nil {
					return err
				}
			}
		}
		if err := writeBitDepth(bw, bd); err != nil {
			return err
		}
		bw.writeBool(hdr.modular16Bit)
		if len(hdr.extraChannels) > 256 {
			return formatErr("header", "too many extra channels")
		}
		if err := bw.writeU32(uint32(len(hdr.extraChannels)), 0, 0, 1, 0, 2, 4, 1, 12); err != nil {
			return err
		}
		for _, ec := range hdr.extraChannels {
			if err := writeExtraChannelInfo(bw, ec); err != nil {
				return err
			}
		}
		bw.writeBool(hdr.xybEncoded)
		if err := writeColorEncoding(bw, ce); err != nil {
			return err
		}
		if extraFields {
			if err := writeToneMapping(bw, tm); err != nil {
				return err
			}
		}
		bw.writeU64(0)
	}
	om := hdr.opsinMatrix
	if om == (OpsinInverseMatrix{}) {
		om = defaultOpsinInverseMatrix
	}
	customOM := hdr.xybEncoded && om != defaultOpsinInverseMatrix
	up2 := hdr.up2Weights
	if !hdr.hasCustomUp2 && up2 == ([15]float32{}) {
		up2 = defaultUp2Weights
	}
	up4 := hdr.up4Weights
	if !hdr.hasCustomUp4 && up4 == ([55]float32{}) {
		up4 = defaultUp4Weights
	}
	up8 := hdr.up8Weights
	if !hdr.hasCustomUp8 && up8 == ([210]float32{}) {
		up8 = defaultUp8Weights
	}
	customUp2 := hdr.hasCustomUp2 || up2 != defaultUp2Weights
	customUp4 := hdr.hasCustomUp4 || up4 != defaultUp4Weights
	customUp8 := hdr.hasCustomUp8 || up8 != defaultUp8Weights
	defaultTransform := !customOM && !customUp2 && !customUp4 && !customUp8
	bw.writeBool(defaultTransform)
	if !defaultTransform {
		if hdr.xybEncoded {
			if err := writeOpsinInverseMatrix(bw, om); err != nil {
				return err
			}
		}
		var cwMask uint64
		if customUp2 {
			cwMask |= 1
		}
		if customUp4 {
			cwMask |= 2
		}
		if customUp8 {
			cwMask |= 4
		}
		bw.writeBits(cwMask, 3)
		if customUp2 {
			for i := range 15 {
				if err := validateF16(up2[i]); err != nil {
					return formatErr("header", "invalid up2 weight")
				}
				bw.writeF16(up2[i])
			}
		}
		if customUp4 {
			for i := range 55 {
				if err := validateF16(up4[i]); err != nil {
					return formatErr("header", "invalid up4 weight")
				}
				bw.writeF16(up4[i])
			}
		}
		if customUp8 {
			for i := range 210 {
				if err := validateF16(up8[i]); err != nil {
					return formatErr("header", "invalid up8 weight")
				}
				bw.writeF16(up8[i])
			}
		}
	}
	if ce.WantICC {
		if len(hdr.iccProfile) == 0 {
			return formatErr("header", "WantICC set without ICC profile")
		}
		if err := encodeICCProfile(bw, hdr.iccProfile); err != nil {
			return err
		}
	}
	return nil
}

// colorChannels 返回主图像颜色通道数（灰度为1，其余为3）
// 返回: int 颜色通道数
func (h *codestreamHeader) colorChannels() int {
	if h.colorEncoding.ColorSpace == ColorSpaceGray {
		return 1
	}
	return 3
}

// orientedSize 返回应用EXIF方向变换后的逻辑显示宽高
// 返回: int 显示宽度, int 显示高度
func (h *codestreamHeader) orientedSize() (int, int) {
	if h.orientation >= OrientationTranspose {
		return int(h.height), int(h.width)
	}
	return int(h.width), int(h.height)
}
