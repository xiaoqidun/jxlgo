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
	"math"
	"unsafe"
)

// epfStep0NeighborOffsets 保存EPF Step0的12个邻域在行指针表中的行索引与字节偏移
var (
	epfStep0NeighborOffsets = [12][2]int64{
		{3, -4}, {3, 4}, {2, 0}, {4, 0},
		{2, 4}, {4, 4}, {4, -4}, {2, -4},
		{3, -8}, {3, 8}, {5, 0}, {1, 0},
	}
	idctSIMDConstF64      = buildIDCTConstF64()
	idctSIMDConstF32      = buildIDCTConstF32(&idctSIMDConstF64)
	idctSIMDConstLargeF32 = buildIDCTLeeLargeConstF32()
	fdctSIMDConstF64      = buildFDCTConstF64(&idctSIMDConstF64)
	fdctSIMDConstF32      = buildFDCTConstF32(&fdctSIMDConstF64)
	fdctSIMDConstLargeF32 = buildFDCTLeeLargeConstF32()
	ycbcrSIMDConsts       = [5]float32{
		float32(128.0 / 255.0),
		float32(1.402),
		float32(0.34413628620102214),
		float32(0.71413628620102214),
		float32(1.772),
	}
	rgbToYCbCrSIMDConsts = [9]float64{
		0.299,
		0.587,
		0.114,
		128.0 / 255.0,
		-0.1687358916478555,
		-0.3312641083521445,
		0.5,
		-0.4186875891583452,
		-0.0813124108416548,
	}
	srgbSIMDConsts = [31]uint32{
		0x7fffffff,
		0x80000000,
		0x58800000,
		0x004afb0d,
		0x007fffff,
		0x3f3504f3,
		127,
		math.Float32bits(1.0),
		math.Float32bits(float32(2.0 / math.Ln2)),
		math.Float32bits(float32(2.0 / (3.0 * math.Ln2))),
		math.Float32bits(float32(2.0 / (5.0 * math.Ln2))),
		math.Float32bits(float32(2.0 / (7.0 * math.Ln2))),
		math.Float32bits(float32(2.0 / (9.0 * math.Ln2))),
		0x4b400000,
		0x4b3fff81,
		math.Float32bits(float32(math.Ln2)),
		math.Float32bits(float32(math.Ln2 * math.Ln2 / 2.0)),
		math.Float32bits(float32(math.Ln2 * math.Ln2 * math.Ln2 / 6.0)),
		math.Float32bits(float32(math.Pow(math.Ln2, 4) / 24.0)),
		math.Float32bits(float32(math.Pow(math.Ln2, 5) / 120.0)),
		math.Float32bits(float32(math.Pow(math.Ln2, 6) / 720.0)),
		math.Float32bits(float32(math.Pow(math.Ln2, 7) / 5040.0)),
		math.Float32bits(0.0031308),
		math.Float32bits(12.92),
		math.Float32bits(float32(1.0 / 2.4)),
		math.Float32bits(1.055),
		math.Float32bits(0.055),
		math.Float32bits(0.04045),
		math.Float32bits(float32(1.0 / 12.92)),
		math.Float32bits(float32(1.0 / 1.055)),
		math.Float32bits(2.4),
	}
	packFloatF64Consts = [5]float64{
		0.0,
		1.0,
		255.0,
		65535.0,
		0.5,
	}
	packU8AlphaConsts  = [4]uint32{255, 255, 255, 255}
	packU16AlphaConsts = [4]uint32{65535, 65535, 65535, 65535}
	packBSwap16Mask    = [32]byte{
		1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14,
		1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14,
	}
	scaledXYBSIMDConsts = [8]float64{
		scaledXYBOffX,
		scaledXYBMulX,
		scaledXYBMulY,
		scaledXYBOffB,
		scaledXYBMulB,
		invScaledXYBMulX,
		invScaledXYBMulY,
		invScaledXYBMulB,
	}
	upsample2xConsts     = [2]float32{0.25, 0.75}
	linearGraySIMDConsts = [3]float64{
		0.21263900587151036,
		0.71516867876775593,
		0.07219231536073371,
	}
)

// gaborishRowArgs 封装Gaborish单行SIMD计算所需的行指针、长度与卷积权重
type gaborishRowArgs struct {
	rM  *float32
	r0  *float32
	rP  *float32
	dst *float32
	n   int64
	wc  float32
	wa  float32
	wd  float32
}

// epfSADHVArgs 封装EPF Step1单行三通道水平与垂直加权SAD计算参数
type epfSADHVArgs struct {
	p0M *float32
	p0C *float32
	p1M *float32
	p1C *float32
	p2M *float32
	p2C *float32
	h   *float32
	v   *float32
	n   int64
	s0  float32
	s1  float32
	s2  float32
}

// epfStep1Row3ChArgs 封装EPF Step1单行三通道基于预计算H/V的滤波参数
type epfStep1Row3ChArgs struct {
	p0M *float32
	p0C *float32
	p0P *float32
	p1M *float32
	p1C *float32
	p1P *float32
	p2M *float32
	p2C *float32
	p2P *float32
	hM  *float32
	hC  *float32
	hP  *float32
	vM  *float32
	vC  *float32
	vP1 *float32
	vP2 *float32
	inv *float32
	o0  *float32
	o1  *float32
	o2  *float32
	n   int64
}

// epfStep2Row3ChArgs 封装EPF Step2单行三通道滤波参数
type epfStep2Row3ChArgs struct {
	p0M *float32
	p0C *float32
	p0P *float32
	p1M *float32
	p1C *float32
	p1P *float32
	p2M *float32
	p2C *float32
	p2P *float32
	inv *float32
	o0  *float32
	o1  *float32
	o2  *float32
	n   int64
	s0  float32
	s1  float32
	s2  float32
}

// epfStep0Row3ChArgs 封装EPF Step0单行三通道滤波参数
type epfStep0Row3ChArgs struct {
	p0      [7]*float32
	p1      [7]*float32
	p2      [7]*float32
	inv     *float32
	o0      *float32
	o1      *float32
	o2      *float32
	offsets *[12][2]int64
	n       int64
	s0      float32
	s1      float32
	s2      float32
}

// idctConstF32 保存单精度SIMD一维与二维IDCT所需的全部旋转与Lee乘数常量
type idctConstF32 struct {
	base    [13]float32
	sec16   [8]float32
	s2Sec16 [8]float32
	sec32   [16]float32
	s2Sec32 [16]float32
}

// idctConstF64 保存双精度SIMD一维与二维IDCT所需的全部旋转与Lee乘数常量
type idctConstF64 struct {
	base    [13]float64
	sec16   [8]float64
	s2Sec16 [8]float64
	sec32   [16]float64
	s2Sec32 [16]float64
}

// idctColF32Args 封装单精度SIMD列IDCT与8x8二维IDCT参数
type idctColF32Args struct {
	src         *float32
	dst         *float32
	c           *idctConstF32
	strideBytes int64
	cols        int64
	unscaled    int64
}

// idctColF64Args 封装双精度SIMD列IDCT与8x8二维IDCT参数
type idctColF64Args struct {
	src         *float64
	dst         *float64
	c           *idctConstF64
	strideBytes int64
	cols        int64
	unscaled    int64
}

// xybRowArgs 封装XYB至线性sRGB向量转换参数
type xybRowArgs struct {
	x    *float32
	y    *float32
	b    *float32
	n    int64
	cb   [3]float32
	bias [3]float32
	mat  [9]float32
}

// ycbcrRowArgs 封装YCbCr至RGB向量转换参数
type ycbcrRowArgs struct {
	cb *float32
	y  *float32
	cr *float32
	n  int64
}

// srgbSliceArgs 封装sRGB传递函数SIMD单平面原地转换参数
type srgbSliceArgs struct {
	plane *float32
	n     int64
}

// packFloat32RowArgs 封装浮点平面按行打包量化为8位或16位交错像素缓冲的参数
type packFloat32RowArgs struct {
	r      *float32
	g      *float32
	b      *float32
	a      *float32
	dst    *byte
	n      int64
	premul int64
}

// packInt32RowArgs 封装整数平面按行钳制打包为8位NRGBA或RGBA交错像素缓冲的参数
type packInt32RowArgs struct {
	r      *int32
	g      *int32
	b      *int32
	a      *int32
	dst    *byte
	n      int64
	premul int64
}

// scaleXYBArgs 封装ScaledXYB正向与反向SIMD缩放参数
type scaleXYBArgs struct {
	x *float32
	y *float32
	b *float32
	n int64
}

// upsampleH2xRowArgs 封装水平2倍双抽头上采样中段行SIMD参数
type upsampleH2xRowArgs struct {
	src *float32
	dst *float32
	n   int64
}

// upsampleV2xRowArgs 封装垂直2倍双抽头上采样双行输出SIMD参数
type upsampleV2xRowArgs struct {
	rA *float32
	rB *float32
	rC *float32
	d0 *float32
	d1 *float32
	n  int64
}

// inverseRCTArgs 封装Modular可逆颜色逆变换SIMD参数
type inverseRCTArgs struct {
	c0  *int32
	c1  *int32
	c2  *int32
	o0  *int32
	o1  *int32
	o2  *int32
	n   int64
	typ int64
}

// vertISqueezeRowArgs 封装Modular垂直逆Squeeze单行SIMD参数
type vertISqueezeRowArgs struct {
	r1     *int32
	r2     *int32
	r1Next *int32
	roTop  *int32
	ro0    *int32
	ro1    *int32
	n      int64
}

// invGaborishRowArgs 封装逆Gaborish 5x5对称单行SIMD卷积所需的5行源指针、目标指针、长度与核系数
type invGaborishRowArgs struct {
	rm2 *float32
	rm1 *float32
	r0  *float32
	rp1 *float32
	rp2 *float32
	dst *float32
	n   int64
	k00 float32
	k01 float32
	k11 float32
	k02 float32
	k12 float32
	k22 float32
}

// fdctConstF64 保存双精度SIMD一维与二维正向DCT所需的旋转、缩放与Lee乘数常量
type fdctConstF64 struct {
	base         [13]float64
	sec16        [8]float64
	s2Sec16Div16 [8]float64
	sec32        [16]float64
	s2Sec32Div32 [16]float64
	eighth       float64
	half         float64
}

// fdctLeeSplitF64Args 封装双精度大尺寸正向DCT的Lee偶奇行分解SIMD参数
type fdctLeeSplitF64Args struct {
	src      *float64
	ev       *float64
	od       *float64
	sec      *float64
	half     int64
	cols     int64
	unscaled int64
}

// fdctLeeMergeF64Args 封装双精度大尺寸正向DCT的Lee偶奇行合并SIMD参数
type fdctLeeMergeF64Args struct {
	ev   *float64
	od   *float64
	dst  *float64
	half int64
	cols int64
}

// fdctColF64Args 封装双精度SIMD列正向DCT与8x8二维正向DCT参数
type fdctColF64Args struct {
	src         *float64
	dst         *float64
	c           *fdctConstF64
	strideBytes int64
	cols        int64
	unscaled    int64
}

// linearSRGBToXYBArgs 封装线性sRGB至XYB双精度SIMD转换所需的输入输出平面指针、长度、缩放矩阵与偏置参数
type linearSRGBToXYBArgs struct {
	r    *float32
	g    *float32
	b    *float32
	xOut *float32
	yOut *float32
	bOut *float32
	n    int64
	mat  [9]float64
	bias [3]float64
	cb   [3]float64
}

// rgbToYCbCrArgs 封装RGB至JXL YCbCr双精度SIMD转换所需的输入输出平面指针与长度
type rgbToYCbCrArgs struct {
	r  *float32
	g  *float32
	b  *float32
	cb *float32
	y  *float32
	cr *float32
	n  int64
}

// vertFSqueezeAvgRowArgs 封装Modular垂直正向Squeeze单行均值SIMD参数
type vertFSqueezeAvgRowArgs struct {
	s0 *int32
	s1 *int32
	r1 *int32
	n  int64
}

// vertFSqueezeResRowArgs 封装Modular垂直正向Squeeze单行残差SIMD参数
type vertFSqueezeResRowArgs struct {
	s0     *int32
	s1     *int32
	r1     *int32
	r1Next *int32
	top    *int32
	r2     *int32
	n      int64
}

// horizFSqueezeAvgRowArgs 封装Modular水平正向Squeeze单行均值SIMD参数
type horizFSqueezeAvgRowArgs struct {
	src *int32
	r1  *int32
	w2  int64
}

// horizFSqueezeResRowArgs 封装Modular水平正向Squeeze内区单行残差SIMD参数
type horizFSqueezeResRowArgs struct {
	src *int32
	r1  *int32
	r2  *int32
	n   int64
}

// horizISqueezeRowsArgs 封装Modular水平逆Squeeze多行并行向量重建参数
type horizISqueezeRowsArgs struct {
	r1 *int32
	r2 *int32
	ro *int32
	w1 int64
	w2 int64
}

// idctLeeLargeConstF32 保存64、128与256点单精度Lee分解IDCT所需的静态余弦倒数常量表
type idctLeeLargeConstF32 struct {
	sec64    [32]float32
	s2Sec64  [32]float32
	sec128   [64]float32
	s2Sec128 [64]float32
	sec256   [128]float32
	s2Sec256 [128]float32
}

// idctLeeSplitF32Args 封装单精度大尺寸IDCT的Lee偶奇行分解SIMD参数
type idctLeeSplitF32Args struct {
	src  *float32
	ev   *float32
	od   *float32
	half int64
	cols int64
}

// idctLeeMergeF32Args 封装单精度大尺寸IDCT的Lee蝶形合并SIMD参数
type idctLeeMergeF32Args struct {
	ev   *float32
	od   *float32
	dst  *float32
	sec  *float32
	half int64
	cols int64
}

// upsample5x5RowArgs 封装5x5非可分离上采样内区单源行SIMD卷积参数
type upsample5x5RowArgs struct {
	rows      [5]*float32
	dst       *float32
	kern      *float32
	dstStride int64
	nSrc      int64
	factor    int64
	dstRows   int64
}

// mat3RowArgs 封装三通道浮点平面3x3广色域双精度矩阵乘SIMD参数
type mat3RowArgs struct {
	r   *float32
	g   *float32
	b   *float32
	n   int64
	mat [9]float64
}

// mergeLinearGrayArgs 封装线性RGB三通道双精度加权合并为单通道灰度的SIMD参数
type mergeLinearGrayArgs struct {
	r *float32
	g *float32
	b *float32
	n int64
}

// epfSADHV1ChArgs 封装EPF Step1单通道单行水平与垂直加权SAD计算参数
type epfSADHV1ChArgs struct {
	pM   *float32
	pC   *float32
	h    *float32
	v    *float32
	n    int64
	sSum float32
}

// epfStep0Row1ChArgs 封装EPF Step0单通道单行12邻域滤波参数
type epfStep0Row1ChArgs struct {
	p       [7]*float32
	inv     *float32
	o       *float32
	offsets *[12][2]int64
	n       int64
}

// epfStep1Row1ChArgs 封装EPF Step1单通道单行基于预计算H/V的滤波参数
type epfStep1Row1ChArgs struct {
	pM  *float32
	pC  *float32
	pP  *float32
	hM  *float32
	hC  *float32
	hP  *float32
	vM  *float32
	vC  *float32
	vP1 *float32
	vP2 *float32
	inv *float32
	o   *float32
	n   int64
}

// epfStep2Row1ChArgs 封装EPF Step2单通道单行4邻域滤波参数
type epfStep2Row1ChArgs struct {
	pM  *float32
	pC  *float32
	pP  *float32
	inv *float32
	o   *float32
	n   int64
}

// mat3F64Args 封装三通道双精度切片原地3x3矩阵乘SIMD参数
type mat3F64Args struct {
	x   *float64
	y   *float64
	z   *float64
	n   int64
	mat [9]float64
}

// mat3F32ToF64Args 封装单精度三通道转双精度三通道3x3矩阵乘SIMD参数
type mat3F32ToF64Args struct {
	r   *float32
	g   *float32
	b   *float32
	x   *float64
	y   *float64
	z   *float64
	n   int64
	mat [9]float64
}

// mat3F64ToF32Args 封装双精度三通道转单精度三通道3x3矩阵乘SIMD参数
type mat3F64ToF32Args struct {
	x   *float64
	y   *float64
	z   *float64
	r   *float32
	g   *float32
	b   *float32
	n   int64
	mat [9]float64
}

// clut3DF64Args 封装三维ICC查找表批量四面体插值SIMD参数
type clut3DF64Args struct {
	in0   *float64
	in1   *float64
	in2   *float64
	out0  *float64
	out1  *float64
	out2  *float64
	out3  *float64
	clut  *float64
	n     int64
	g0    int64
	g1    int64
	g2    int64
	s0    int64
	s1    int64
	s2    int64
	outCh int64
}

// clut4DF64Args 封装四维ICC查找表批量多线性张量积插值SIMD参数
type clut4DF64Args struct {
	in0   *float64
	in1   *float64
	in2   *float64
	in3   *float64
	out0  *float64
	out1  *float64
	out2  *float64
	out3  *float64
	clut  *float64
	n     int64
	g0    int64
	g1    int64
	g2    int64
	g3    int64
	s0    int64
	s1    int64
	s2    int64
	s3    int64
	outCh int64
}

// transposeF32Args 封装单精度矩形矩阵分块转置SIMD参数
type transposeF32Args struct {
	src  *float32
	dst  *float32
	rows int64
	cols int64
}

// fdctConstF32 保存单精度SIMD正向1D与2D DCT所需的全部旋转与Lee乘数常量
type fdctConstF32 struct {
	base         [13]float32
	sec16        [8]float32
	s2Sec16Div16 [8]float32
	sec32        [16]float32
	s2Sec32Div32 [16]float32
	eighth       float32
	half         float32
}

// fdctLeeLargeConstF32 保存64至256点单精度正向Lee分解所需的余弦缩放表
type fdctLeeLargeConstF32 struct {
	sec64          [32]float32
	s2Sec64Div64   [32]float32
	sec128         [64]float32
	s2Sec128Div128 [64]float32
	sec256         [128]float32
	s2Sec256Div256 [128]float32
}

// fdctColF32Args 封装单精度SIMD列正向DCT与带源步长8x8二维正向DCT参数
type fdctColF32Args struct {
	src         *float32
	dst         *float32
	c           *fdctConstF32
	strideBytes int64
	cols        int64
	unscaled    int64
}

// quantACBlockF32Args 封装单精度VarDCT交流系数8路死区量化与可选CfL融合SIMD参数
type quantACBlockF32Args struct {
	raw      *float32
	invDQ    *float32
	recY     *float32
	resOut   *float32
	qOut     *int32
	n        int64
	invMul   float32
	kCfL     float32
	t01      float32
	t12      float32
	deadZone float32
}

// buildIDCTConstF64 静态构建双精度SIMD IDCT旋转与Lee余弦倒数常量表
// 返回: idctConstF64 填充完成的双精度常量表结构
func buildIDCTConstF64() idctConstF64 {
	var c idctConstF64
	c.base = [13]float64{
		idctCosPi4, idctCosPi8, idctCos3Pi8, idctS2CosPi8, idctS2Cos3P8,
		idctInv2C80, idctInv2C81, idctInv2C82, idctInv2C83,
		idctS2I2C80, idctS2I2C81, idctS2I2C82, idctS2I2C83,
	}
	for k := range 8 {
		v := 0.5 / math.Cos(math.Pi*(float64(k)+0.5)/16.0)
		c.sec16[k] = v
		c.s2Sec16[k] = math.Sqrt2 * v
	}
	for k := range 16 {
		v := 0.5 / math.Cos(math.Pi*(float64(k)+0.5)/32.0)
		c.sec32[k] = v
		c.s2Sec32[k] = math.Sqrt2 * v
	}
	return c
}

// buildIDCTConstF32 由双精度IDCT常量表转换生成单精度SIMD IDCT常量表
// 入参: src 双精度IDCT常量表指针
// 返回: idctConstF32 填充完成的单精度常量表结构
func buildIDCTConstF32(src *idctConstF64) idctConstF32 {
	var c idctConstF32
	for i := range 13 {
		c.base[i] = float32(src.base[i])
	}
	for i := range 8 {
		c.sec16[i] = float32(src.sec16[i])
		c.s2Sec16[i] = float32(src.s2Sec16[i])
	}
	for i := range 16 {
		c.sec32[i] = float32(src.sec32[i])
		c.s2Sec32[i] = float32(src.s2Sec32[i])
	}
	return c
}

// buildFDCTConstF64 由双精度IDCT常量表衍生构建双精度SIMD正向DCT常量表
// 入参: src 双精度IDCT常量表指针
// 返回: fdctConstF64 填充完成的双精度正向DCT常量表结构
func buildFDCTConstF64(src *idctConstF64) fdctConstF64 {
	var c fdctConstF64
	c.base = [13]float64{
		src.base[0], src.base[1], src.base[2],
		src.base[3] * 0.125, src.base[4] * 0.125,
		src.base[5], src.base[6], src.base[7], src.base[8],
		src.base[9] * 0.125, src.base[10] * 0.125, src.base[11] * 0.125, src.base[12] * 0.125,
	}
	for i := range 8 {
		c.sec16[i] = src.sec16[i]
		c.s2Sec16Div16[i] = src.s2Sec16[i] * (1.0 / 16.0)
	}
	for i := range 16 {
		c.sec32[i] = src.sec32[i]
		c.s2Sec32Div32[i] = src.s2Sec32[i] * (1.0 / 32.0)
	}
	c.eighth = 0.125
	c.half = 0.5
	return c
}

// invGaborishRowGo 纯Go参考实现，计算已镜像填充行的5x5对称逆Gaborish卷积
// 入参: args 5行源指针、目标指针、长度与对称核系数参数结构体
func invGaborishRowGo(args *invGaborishRowArgs) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	rm2 := unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.rm2), -8)), n+4)
	rm1 := unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.rm1), -8)), n+4)
	r0 := unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.r0), -8)), n+4)
	rp1 := unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.rp1), -8)), n+4)
	rp2 := unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.rp2), -8)), n+4)
	dst := unsafe.Slice(args.dst, n)
	k00, k01, k11, k02, k12, k22 := args.k00, args.k01, args.k11, args.k02, args.k12, args.k22
	_ = rm2[n+3]
	_ = rm1[n+3]
	_ = r0[n+3]
	_ = rp1[n+3]
	_ = rp2[n+3]
	_ = dst[n-1]
	for x := range n {
		i := x + 2
		s00 := r0[i]
		s01 := (r0[i-1] + r0[i+1]) + (rm1[i] + rp1[i])
		s11 := (rm1[i-1] + rm1[i+1]) + (rp1[i-1] + rp1[i+1])
		s02 := (r0[i-2] + r0[i+2]) + (rm2[i] + rp2[i])
		s12 := ((rm1[i-2] + rm1[i+2]) + (rp1[i-2] + rp1[i+2])) + ((rm2[i-1] + rm2[i+1]) + (rp2[i-1] + rp2[i+1]))
		s22 := (rm2[i-2] + rm2[i+2]) + (rp2[i-2] + rp2[i+2])
		dst[x] = (((k00*s00 + k01*s01) + k11*s11) + k02*s02) + (k12*s12 + k22*s22)
	}
}

// gaborishRowGo 纯Go参考实现，计算已镜像填充行的3x3对称Gaborish卷积
// 入参: args 行指针、长度与归一化卷积权重参数结构体
func gaborishRowGo(args *gaborishRowArgs) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	rM := unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.rM), -4)), n+2)
	r0 := unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.r0), -4)), n+2)
	rP := unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.rP), -4)), n+2)
	dst := unsafe.Slice(args.dst, n)
	wc, wa, wd := args.wc, args.wa, args.wd
	_ = rM[n+1]
	_ = r0[n+1]
	_ = rP[n+1]
	_ = dst[n-1]
	for x := range n {
		i := x + 1
		adj := (rM[i] + rP[i]) + (r0[i-1] + r0[i+1])
		diag := (rM[i-1] + rM[i+1]) + (rP[i-1] + rP[i+1])
		dst[x] = (wc*r0[i] + wa*adj) + wd*diag
	}
}

// epfSADHorizVert3ChGo 纯Go参考实现，计算三通道单行水平与垂直相邻加权SAD
// 入参: args 源行指针、目标H/V行指针与通道权重参数结构体
func epfSADHorizVert3ChGo(args *epfSADHVArgs) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	p0C := unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.p0C), -4)), n+1)
	p1C := unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.p1C), -4)), n+1)
	p2C := unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.p2C), -4)), n+1)
	hOut := unsafe.Slice(args.h, n)
	s0, s1, s2 := args.s0, args.s1, args.s2
	_ = p0C[n]
	_ = p1C[n]
	_ = p2C[n]
	_ = hOut[n-1]
	if args.v == nil {
		for x := range n {
			i := x + 1
			hOut[x] = (absf32(p0C[i]-p0C[i-1])*s0 + absf32(p1C[i]-p1C[i-1])*s1) + absf32(p2C[i]-p2C[i-1])*s2
		}
		return
	}
	p0M := unsafe.Slice(args.p0M, n)
	p1M := unsafe.Slice(args.p1M, n)
	p2M := unsafe.Slice(args.p2M, n)
	vOut := unsafe.Slice(args.v, n)
	_ = p0M[n-1]
	_ = p1M[n-1]
	_ = p2M[n-1]
	_ = vOut[n-1]
	for x := range n {
		i := x + 1
		c0, c1, c2 := p0C[i], p1C[i], p2C[i]
		hOut[x] = (absf32(c0-p0C[i-1])*s0 + absf32(c1-p1C[i-1])*s1) + absf32(c2-p2C[i-1])*s2
		vOut[x] = (absf32(c0-p0M[x])*s0 + absf32(c1-p1M[x])*s1) + absf32(c2-p2M[x])*s2
	}
}

// epfStep1Row3ChGo 纯Go参考实现，基于预计算水平与垂直加权SAD执行EPF Step1三通道单行滤波
// 入参: args 源行指针、H/V行指针、逆强度表与输出行指针参数结构体
func epfStep1Row3ChGo(args *epfStep1Row3ChArgs) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	p0M := unsafe.Slice(args.p0M, n)
	p0C := unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.p0C), -4)), n+2)
	p0P := unsafe.Slice(args.p0P, n)
	p1M := unsafe.Slice(args.p1M, n)
	p1C := unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.p1C), -4)), n+2)
	p1P := unsafe.Slice(args.p1P, n)
	p2M := unsafe.Slice(args.p2M, n)
	p2C := unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.p2C), -4)), n+2)
	p2P := unsafe.Slice(args.p2P, n)
	hM := unsafe.Slice(args.hM, n+1)
	hC := unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.hC), -4)), n+3)
	hP := unsafe.Slice(args.hP, n+1)
	vM := unsafe.Slice(args.vM, n)
	vC := unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.vC), -4)), n+2)
	vP1 := unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.vP1), -4)), n+2)
	vP2 := unsafe.Slice(args.vP2, n)
	inv := unsafe.Slice(args.inv, n)
	o0 := unsafe.Slice(args.o0, n)
	o1 := unsafe.Slice(args.o1, n)
	o2 := unsafe.Slice(args.o2, n)
	_ = p0M[n-1]
	_ = p0C[n+1]
	_ = p0P[n-1]
	_ = p1M[n-1]
	_ = p1C[n+1]
	_ = p1P[n-1]
	_ = p2M[n-1]
	_ = p2C[n+1]
	_ = p2P[n-1]
	_ = hM[n]
	_ = hC[n+2]
	_ = hP[n]
	_ = vM[n-1]
	_ = vC[n+1]
	_ = vP1[n+1]
	_ = vP2[n-1]
	_ = inv[n-1]
	_ = o0[n-1]
	_ = o1[n-1]
	_ = o2[n-1]
	for x := range n {
		iv := inv[x]
		i := x + 1
		a0, a1, a2 := p0C[i], p1C[i], p2C[i]
		if !(iv < float32(math.MaxFloat32)) {
			o0[x], o1[x], o2[x] = a0, a1, a2
			continue
		}
		sumW := float32(1.0)
		sum0, sum1, sum2 := a0, a1, a2
		dL := ((hC[i] + hC[i-1]) + hC[i+1]) + (hM[x] + hP[x])
		if wt := 1.0 - dL*iv; wt > 0 {
			sumW += wt
			sum0 += p0C[i-1] * wt
			sum1 += p1C[i-1] * wt
			sum2 += p2C[i-1] * wt
		}
		dR := ((hC[i+1] + hC[i]) + hC[i+2]) + (hM[x+1] + hP[x+1])
		if wt := 1.0 - dR*iv; wt > 0 {
			sumW += wt
			sum0 += p0C[i+1] * wt
			sum1 += p1C[i+1] * wt
			sum2 += p2C[i+1] * wt
		}
		dU := ((vC[i] + vC[i-1]) + vC[i+1]) + (vM[x] + vP1[i])
		if wt := 1.0 - dU*iv; wt > 0 {
			sumW += wt
			sum0 += p0M[x] * wt
			sum1 += p1M[x] * wt
			sum2 += p2M[x] * wt
		}
		dD := ((vP1[i] + vP1[i-1]) + vP1[i+1]) + (vC[i] + vP2[x])
		if wt := 1.0 - dD*iv; wt > 0 {
			sumW += wt
			sum0 += p0P[x] * wt
			sum1 += p1P[x] * wt
			sum2 += p2P[x] * wt
		}
		invW := 1.0 / sumW
		o0[x] = sum0 * invW
		o1[x] = sum1 * invW
		o2[x] = sum2 * invW
	}
}

// epfStep2Row3ChGo 纯Go参考实现，执行EPF Step2三通道单行4点单点SAD滤波
// 入参: args 源行指针、逆强度表、通道权重与输出行指针参数结构体
func epfStep2Row3ChGo(args *epfStep2Row3ChArgs) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	p0M := unsafe.Slice(args.p0M, n)
	p0C := unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.p0C), -4)), n+2)
	p0P := unsafe.Slice(args.p0P, n)
	p1M := unsafe.Slice(args.p1M, n)
	p1C := unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.p1C), -4)), n+2)
	p1P := unsafe.Slice(args.p1P, n)
	p2M := unsafe.Slice(args.p2M, n)
	p2C := unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.p2C), -4)), n+2)
	p2P := unsafe.Slice(args.p2P, n)
	inv := unsafe.Slice(args.inv, n)
	o0 := unsafe.Slice(args.o0, n)
	o1 := unsafe.Slice(args.o1, n)
	o2 := unsafe.Slice(args.o2, n)
	s0, s1, s2 := args.s0, args.s1, args.s2
	_ = p0M[n-1]
	_ = p0C[n+1]
	_ = p0P[n-1]
	_ = p1M[n-1]
	_ = p1C[n+1]
	_ = p1P[n-1]
	_ = p2M[n-1]
	_ = p2C[n+1]
	_ = p2P[n-1]
	_ = inv[n-1]
	_ = o0[n-1]
	_ = o1[n-1]
	_ = o2[n-1]
	for x := range n {
		iv := inv[x]
		i := x + 1
		a0, a1, a2 := p0C[i], p1C[i], p2C[i]
		if !(iv < float32(math.MaxFloat32)) {
			o0[x], o1[x], o2[x] = a0, a1, a2
			continue
		}
		sumW := float32(1.0)
		sum0, sum1, sum2 := a0, a1, a2
		dL := (absf32(a0-p0C[i-1])*s0 + absf32(a1-p1C[i-1])*s1) + absf32(a2-p2C[i-1])*s2
		if wt := 1.0 - dL*iv; wt > 0 {
			sumW += wt
			sum0 += p0C[i-1] * wt
			sum1 += p1C[i-1] * wt
			sum2 += p2C[i-1] * wt
		}
		dR := (absf32(a0-p0C[i+1])*s0 + absf32(a1-p1C[i+1])*s1) + absf32(a2-p2C[i+1])*s2
		if wt := 1.0 - dR*iv; wt > 0 {
			sumW += wt
			sum0 += p0C[i+1] * wt
			sum1 += p1C[i+1] * wt
			sum2 += p2C[i+1] * wt
		}
		dU := (absf32(a0-p0M[x])*s0 + absf32(a1-p1M[x])*s1) + absf32(a2-p2M[x])*s2
		if wt := 1.0 - dU*iv; wt > 0 {
			sumW += wt
			sum0 += p0M[x] * wt
			sum1 += p1M[x] * wt
			sum2 += p2M[x] * wt
		}
		dD := (absf32(a0-p0P[x])*s0 + absf32(a1-p1P[x])*s1) + absf32(a2-p2P[x])*s2
		if wt := 1.0 - dD*iv; wt > 0 {
			sumW += wt
			sum0 += p0P[x] * wt
			sum1 += p1P[x] * wt
			sum2 += p2P[x] * wt
		}
		invW := 1.0 / sumW
		o0[x] = sum0 * invW
		o1[x] = sum1 * invW
		o2[x] = sum2 * invW
	}
}

// epfStep0Row3ChGo 纯Go参考实现，执行EPF Step0三通道单行12邻域5点十字SAD滤波
// 入参: args 7行源指针表、逆强度表、通道权重与输出行指针参数结构体
func epfStep0Row3ChGo(args *epfStep0Row3ChArgs) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	var p0, p1, p2 [7][]float32
	for r := range 7 {
		p0[r] = unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.p0[r]), -12)), n+6)
		p1[r] = unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.p1[r]), -12)), n+6)
		p2[r] = unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.p2[r]), -12)), n+6)
	}
	inv := unsafe.Slice(args.inv, n)
	o0 := unsafe.Slice(args.o0, n)
	o1 := unsafe.Slice(args.o1, n)
	o2 := unsafe.Slice(args.o2, n)
	s0, s1, s2 := args.s0, args.s1, args.s2
	_ = inv[n-1]
	_ = o0[n-1]
	_ = o1[n-1]
	_ = o2[n-1]
	for x := range n {
		iv := inv[x]
		i := x + 3
		a0c, a0l, a0r, a0u, a0d := p0[3][i], p0[3][i-1], p0[3][i+1], p0[2][i], p0[4][i]
		a1c, a1l, a1r, a1u, a1d := p1[3][i], p1[3][i-1], p1[3][i+1], p1[2][i], p1[4][i]
		a2c, a2l, a2r, a2u, a2d := p2[3][i], p2[3][i-1], p2[3][i+1], p2[2][i], p2[4][i]
		if !(iv < float32(math.MaxFloat32)) {
			o0[x], o1[x], o2[x] = a0c, a1c, a2c
			continue
		}
		sumW := float32(1.0)
		sum0, sum1, sum2 := a0c, a1c, a2c
		for k := range 12 {
			ry := int(epfStep0NeighborOffsets[k][0])
			dx := int(epfStep0NeighborOffsets[k][1] >> 2)
			j := i + dx
			d0 := ((absf32(a0c-p0[ry][j]) + absf32(a0l-p0[ry][j-1])) + (absf32(a0r-p0[ry][j+1]) + absf32(a0u-p0[ry-1][j]))) + absf32(a0d-p0[ry+1][j])
			d1 := ((absf32(a1c-p1[ry][j]) + absf32(a1l-p1[ry][j-1])) + (absf32(a1r-p1[ry][j+1]) + absf32(a1u-p1[ry-1][j]))) + absf32(a1d-p1[ry+1][j])
			d2 := ((absf32(a2c-p2[ry][j]) + absf32(a2l-p2[ry][j-1])) + (absf32(a2r-p2[ry][j+1]) + absf32(a2u-p2[ry-1][j]))) + absf32(a2d-p2[ry+1][j])
			dist := (d0*s0 + d1*s1) + d2*s2
			if wt := 1.0 - dist*iv; wt > 0 {
				sumW += wt
				sum0 += p0[ry][j] * wt
				sum1 += p1[ry][j] * wt
				sum2 += p2[ry][j] * wt
			}
		}
		invW := 1.0 / sumW
		o0[x] = sum0 * invW
		o1[x] = sum1 * invW
		o2[x] = sum2 * invW
	}
}

// idct1D8F32 执行单精度8点归一化一维DCT-III逆变换
// 入参: in 长度为8的输入频率系数切片, out 长度为8的输出空间样本切片
func idct1D8F32(in, out []float32) {
	c := &idctSIMDConstF32.base
	x0, x1, x2, x3, x4, x5, x6, x7 := in[0], in[1], in[2], in[3], in[4], in[5], in[6], in[7]
	ep0 := x0 + x4
	ep1 := x0 - x4
	eq0 := c[3]*x2 + c[4]*x6
	eq1 := c[4]*x2 - c[3]*x6
	e0 := ep0 + eq0
	e3 := ep0 - eq0
	e1 := ep1 + eq1
	e2 := ep1 - eq1
	u0 := x1
	u1 := x1 + x3
	u2 := x3 + x5
	u3 := x5 + x7
	ot := c[0] * u2
	op0 := u0 + ot
	op1 := u0 - ot
	oq0 := c[1]*u1 + c[2]*u3
	oq1 := c[2]*u1 - c[1]*u3
	o0 := (op0 + oq0) * c[9]
	o3 := (op0 - oq0) * c[12]
	o1 := (op1 + oq1) * c[10]
	o2 := (op1 - oq1) * c[11]
	out[0] = e0 + o0
	out[7] = e0 - o0
	out[1] = e1 + o1
	out[6] = e1 - o1
	out[2] = e2 + o2
	out[5] = e2 - o2
	out[3] = e3 + o3
	out[4] = e3 - o3
}

// idct1D8UnscaledF32 执行单精度8点未归一化一维DCT-III逆变换
// 入参: in 长度为8的输入系数切片, out 长度为8的输出空间样本切片
func idct1D8UnscaledF32(in, out []float32) {
	c := &idctSIMDConstF32.base
	x0, x1, x2, x3, x4, x5, x6, x7 := in[0], in[1], in[2], in[3], in[4], in[5], in[6], in[7]
	et := c[0] * x4
	ep0 := x0 + et
	ep1 := x0 - et
	eq0 := c[1]*x2 + c[2]*x6
	eq1 := c[2]*x2 - c[1]*x6
	e0 := ep0 + eq0
	e3 := ep0 - eq0
	e1 := ep1 + eq1
	e2 := ep1 - eq1
	u0 := x1
	u1 := x1 + x3
	u2 := x3 + x5
	u3 := x5 + x7
	ot := c[0] * u2
	op0 := u0 + ot
	op1 := u0 - ot
	oq0 := c[1]*u1 + c[2]*u3
	oq1 := c[2]*u1 - c[1]*u3
	o0 := (op0 + oq0) * c[5]
	o3 := (op0 - oq0) * c[8]
	o1 := (op1 + oq1) * c[6]
	o2 := (op1 - oq1) * c[7]
	out[0] = e0 + o0
	out[7] = e0 - o0
	out[1] = e1 + o1
	out[6] = e1 - o1
	out[2] = e2 + o2
	out[5] = e2 - o2
	out[3] = e3 + o3
	out[4] = e3 - o3
}

// idct1D16F32 执行单精度16点归一化或未归一化一维DCT-III逆变换
// 入参: in 长度为16的输入频率系数切片, out 长度为16的输出空间样本切片, unscaled 为真时执行未归一化版本
func idct1D16F32(in, out []float32, unscaled bool) {
	var ev, od, evOut, odOut [8]float32
	ev[0], ev[1], ev[2], ev[3], ev[4], ev[5], ev[6], ev[7] = in[0], in[2], in[4], in[6], in[8], in[10], in[12], in[14]
	od[0] = in[1]
	od[1] = in[1] + in[3]
	od[2] = in[3] + in[5]
	od[3] = in[5] + in[7]
	od[4] = in[7] + in[9]
	od[5] = in[9] + in[11]
	od[6] = in[11] + in[13]
	od[7] = in[13] + in[15]
	sec := idctSIMDConstF32.s2Sec16[:]
	if unscaled {
		idct1D8UnscaledF32(ev[:], evOut[:])
		sec = idctSIMDConstF32.sec16[:]
	} else {
		idct1D8F32(ev[:], evOut[:])
	}
	idct1D8UnscaledF32(od[:], odOut[:])
	for i := range 8 {
		u := evOut[i]
		v := odOut[i] * sec[i]
		out[i] = u + v
		out[15-i] = u - v
	}
}

// idct1D32F32 执行单精度32点归一化或未归一化一维DCT-III逆变换
// 入参: in 长度为32的输入频率系数切片, out 长度为32的输出空间样本切片, unscaled 为真时执行未归一化版本
func idct1D32F32(in, out []float32, unscaled bool) {
	var ev, od, evOut, odOut [16]float32
	ev[0] = in[0]
	od[0] = in[1]
	for i := 1; i < 16; i++ {
		ev[i] = in[2*i]
		od[i] = in[2*i-1] + in[2*i+1]
	}
	idct1D16F32(ev[:], evOut[:], unscaled)
	idct1D16F32(od[:], odOut[:], true)
	sec := idctSIMDConstF32.s2Sec32[:]
	if unscaled {
		sec = idctSIMDConstF32.sec32[:]
	}
	for i := range 16 {
		u := evOut[i]
		v := odOut[i] * sec[i]
		out[i] = u + v
		out[31-i] = u - v
	}
}

// idct2D8x8F32Go 纯Go参考实现，按JXL转置约定执行单精度8x8二维IDCT
// 入参: args 输入输出与常量表参数结构体
func idct2D8x8F32Go(args *idctColF32Args) {
	coeffs := unsafe.Slice(args.src, 64)
	out := unsafe.Slice(args.dst, 64)
	var tmp [64]float32
	var col, outCol [8]float32
	for c := range 8 {
		for r := range 8 {
			col[r] = coeffs[r*8+c]
		}
		idct1D8F32(col[:], tmp[c*8:c*8+8])
	}
	for c := range 8 {
		for r := range 8 {
			col[r] = tmp[r*8+c]
		}
		idct1D8F32(col[:], outCol[:])
		for r := range 8 {
			out[r*8+c] = outCol[r]
		}
	}
}

// idctCol16F32Go 纯Go参考实现，对单精度矩阵执行16行逐列IDCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func idctCol16F32Go(args *idctColF32Args) {
	stride := int(args.strideBytes >> 2)
	cols := int(args.cols)
	if cols <= 0 {
		return
	}
	unscaled := args.unscaled != 0
	src := unsafe.Slice(args.src, 16*stride)
	dst := unsafe.Slice(args.dst, 16*stride)
	var col, out [16]float32
	for c := range cols {
		for r := range 16 {
			col[r] = src[r*stride+c]
		}
		idct1D16F32(col[:], out[:], unscaled)
		for r := range 16 {
			dst[r*stride+c] = out[r]
		}
	}
}

// idctCol32F32Go 纯Go参考实现，对单精度矩阵执行32行逐列IDCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func idctCol32F32Go(args *idctColF32Args) {
	stride := int(args.strideBytes >> 2)
	cols := int(args.cols)
	if cols <= 0 {
		return
	}
	unscaled := args.unscaled != 0
	src := unsafe.Slice(args.src, 32*stride)
	dst := unsafe.Slice(args.dst, 32*stride)
	var col, out [32]float32
	for c := range cols {
		for r := range 32 {
			col[r] = src[r*stride+c]
		}
		idct1D32F32(col[:], out[:], unscaled)
		for r := range 32 {
			dst[r*stride+c] = out[r]
		}
	}
}

// idct2D8x8F64Go 纯Go参考实现，按JXL转置约定执行双精度8x8二维IDCT
// 入参: args 输入输出与常量表参数结构体
func idct2D8x8F64Go(args *idctColF64Args) {
	coeffs := unsafe.Slice(args.src, 64)
	out := unsafe.Slice(args.dst, 64)
	var tmp [64]float64
	var col, outCol [8]float64
	for c := range 8 {
		for r := range 8 {
			col[r] = coeffs[r*8+c]
		}
		idct1D8(col[:], tmp[c*8:c*8+8])
	}
	for c := range 8 {
		for r := range 8 {
			col[r] = tmp[r*8+c]
		}
		idct1D8(col[:], outCol[:])
		for r := range 8 {
			out[r*8+c] = outCol[r]
		}
	}
}

// idctCol16F64Go 纯Go参考实现，对双精度矩阵执行16行逐列IDCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func idctCol16F64Go(args *idctColF64Args) {
	stride := int(args.strideBytes >> 3)
	cols := int(args.cols)
	if cols <= 0 {
		return
	}
	unscaled := args.unscaled != 0
	src := unsafe.Slice(args.src, 16*stride)
	dst := unsafe.Slice(args.dst, 16*stride)
	var col, out [16]float64
	for c := range cols {
		for r := range 16 {
			col[r] = src[r*stride+c]
		}
		if unscaled {
			idct1D16UnscaledWithSec(col[:], out[:], idctSIMDConstF64.sec16[:])
		} else {
			idct1D16WithSec(col[:], out[:], idctSIMDConstF64.s2Sec16[:])
		}
		for r := range 16 {
			dst[r*stride+c] = out[r]
		}
	}
}

// idctCol32F64Go 纯Go参考实现，对双精度矩阵执行32行逐列IDCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func idctCol32F64Go(args *idctColF64Args) {
	stride := int(args.strideBytes >> 3)
	cols := int(args.cols)
	if cols <= 0 {
		return
	}
	unscaled := args.unscaled != 0
	src := unsafe.Slice(args.src, 32*stride)
	dst := unsafe.Slice(args.dst, 32*stride)
	var col, out, ev, od, evOut, odOut [32]float64
	for c := range cols {
		for r := range 32 {
			col[r] = src[r*stride+c]
		}
		if !unscaled {
			idct1D32WithSec(col[:], out[:], idctSIMDConstF64.sec16[:], idctSIMDConstF64.s2Sec16[:], idctSIMDConstF64.s2Sec32[:])
		} else {
			ev[0] = col[0]
			od[0] = col[1]
			for i := 1; i < 16; i++ {
				ev[i] = col[2*i]
				od[i] = col[2*i-1] + col[2*i+1]
			}
			idct1D16UnscaledWithSec(ev[:16], evOut[:16], idctSIMDConstF64.sec16[:])
			idct1D16UnscaledWithSec(od[:16], odOut[:16], idctSIMDConstF64.sec16[:])
			for i := range 16 {
				u := evOut[i]
				v := odOut[i] * idctSIMDConstF64.sec32[i]
				out[i] = u + v
				out[31-i] = u - v
			}
		}
		for r := range 32 {
			dst[r*stride+c] = out[r]
		}
	}
}

// fdct1D4 执行展开的4点归一化一维DCT-II正向变换
// 入参: in 长度为4的输入样本切片, out 长度为4的输出频率系数切片
func fdct1D4(in, out []float64) {
	x0, x1, x2, x3 := in[0], in[1], in[2], in[3]
	e0 := x0 + x3
	e1 := x1 + x2
	o0 := x0 - x3
	o1 := x1 - x2
	out[0] = (e0 + e1) * 0.25
	out[2] = (e0 - e1) * 0.25
	out[1] = (idctS2CosPi8*o0 + idctS2Cos3P8*o1) * 0.25
	out[3] = (idctS2Cos3P8*o0 - idctS2CosPi8*o1) * 0.25
}

// fdct1D8 执行展开的8点归一化一维DCT-II正向变换
// 入参: in 长度为8的输入样本切片, out 长度为8的输出频率系数切片
func fdct1D8(in, out []float64) {
	c := &fdctSIMDConstF64.base
	x0, x1, x2, x3, x4, x5, x6, x7 := in[0], in[1], in[2], in[3], in[4], in[5], in[6], in[7]
	e0 := x0 + x7
	e1 := x1 + x6
	e2 := x2 + x5
	e3 := x3 + x4
	ee0 := e0 + e3
	eo0 := e0 - e3
	ee1 := e1 + e2
	eo1 := e1 - e2
	out[0] = (ee0 + ee1) * 0.125
	out[4] = (ee0 - ee1) * 0.125
	out[2] = eo0*c[3] + eo1*c[4]
	out[6] = eo0*c[4] - eo1*c[3]
	o0 := (x0 - x7) * c[9]
	o1 := (x1 - x6) * c[10]
	o2 := (x2 - x5) * c[11]
	o3 := (x3 - x4) * c[12]
	oe0 := o0 + o3
	oo0 := o0 - o3
	oe1 := o1 + o2
	oo1 := o1 - o2
	u0 := oe0 + oe1
	u2 := (oe0 - oe1) * c[0]
	u1 := oo0*c[1] + oo1*c[2]
	u3 := oo0*c[2] - oo1*c[1]
	out[1] = u0 + u1
	out[3] = u1 + u2
	out[5] = u2 + u3
	out[7] = u3
}

// fdct1D8Unscaled 执行展开的8点未归一化一维DCT-II正向变换，作为Lee分治基例
// 入参: in 长度为8的输入样本切片, out 长度为8的输出系数切片
func fdct1D8Unscaled(in, out []float64) {
	c := &fdctSIMDConstF64.base
	x0, x1, x2, x3, x4, x5, x6, x7 := in[0], in[1], in[2], in[3], in[4], in[5], in[6], in[7]
	e0 := x0 + x7
	e1 := x1 + x6
	e2 := x2 + x5
	e3 := x3 + x4
	ee0 := e0 + e3
	eo0 := e0 - e3
	ee1 := e1 + e2
	eo1 := e1 - e2
	out[0] = ee0 + ee1
	out[4] = (ee0 - ee1) * c[0]
	out[2] = eo0*c[1] + eo1*c[2]
	out[6] = eo0*c[2] - eo1*c[1]
	o0 := (x0 - x7) * c[5]
	o1 := (x1 - x6) * c[6]
	o2 := (x2 - x5) * c[7]
	o3 := (x3 - x4) * c[8]
	oe0 := o0 + o3
	oo0 := o0 - o3
	oe1 := o1 + o2
	oo1 := o1 - o2
	u0 := oe0 + oe1
	u2 := (oe0 - oe1) * c[0]
	u1 := oo0*c[1] + oo1*c[2]
	u3 := oo0*c[2] - oo1*c[1]
	out[1] = u0 + u1
	out[3] = u1 + u2
	out[5] = u2 + u3
	out[7] = u3
}

// fdct1D16F64 执行双精度16点归一化或未归一化一维DCT-II正向变换
// 入参: in 长度为16的输入样本切片, out 长度为16的输出频率系数切片, unscaled 为真时执行未归一化版本
func fdct1D16F64(in, out []float64, unscaled bool) {
	var ev, od, evOut, odOut [8]float64
	if unscaled {
		sec := &fdctSIMDConstF64.sec16
		for i := range 8 {
			a, b := in[i], in[15-i]
			ev[i] = a + b
			od[i] = (a - b) * sec[i]
		}
		fdct1D8Unscaled(ev[:], evOut[:])
	} else {
		sec := &fdctSIMDConstF64.s2Sec16Div16
		for i := range 8 {
			a, b := in[i], in[15-i]
			ev[i] = (a + b) * 0.5
			od[i] = (a - b) * sec[i]
		}
		fdct1D8(ev[:], evOut[:])
	}
	fdct1D8Unscaled(od[:], odOut[:])
	for i := range 7 {
		out[2*i] = evOut[i]
		out[2*i+1] = odOut[i] + odOut[i+1]
	}
	out[14] = evOut[7]
	out[15] = odOut[7]
}

// fdct1D32F64 执行双精度32点归一化或未归一化一维DCT-II正向变换
// 入参: in 长度为32的输入样本切片, out 长度为32的输出频率系数切片, unscaled 为真时执行未归一化版本
func fdct1D32F64(in, out []float64, unscaled bool) {
	var ev, od, evOut, odOut [16]float64
	if unscaled {
		sec := &fdctSIMDConstF64.sec32
		for i := range 16 {
			a, b := in[i], in[31-i]
			ev[i] = a + b
			od[i] = (a - b) * sec[i]
		}
		fdct1D16F64(ev[:], evOut[:], true)
	} else {
		sec := &fdctSIMDConstF64.s2Sec32Div32
		for i := range 16 {
			a, b := in[i], in[31-i]
			ev[i] = (a + b) * 0.5
			od[i] = (a - b) * sec[i]
		}
		fdct1D16F64(ev[:], evOut[:], false)
	}
	fdct1D16F64(od[:], odOut[:], true)
	for i := range 15 {
		out[2*i] = evOut[i]
		out[2*i+1] = odOut[i] + odOut[i+1]
	}
	out[30] = evOut[15]
	out[31] = odOut[15]
}

// fdct2D8x8F64Go 纯Go参考实现，按JXL转置约定执行双精度8x8二维正向DCT
// 入参: args 输入输出与常量表参数结构体
func fdct2D8x8F64Go(args *fdctColF64Args) {
	samp := unsafe.Slice(args.src, 64)
	out := unsafe.Slice(args.dst, 64)
	var tmp [64]float64
	var col, outCol [8]float64
	for c := range 8 {
		for r := range 8 {
			col[r] = samp[r*8+c]
		}
		fdct1D8(col[:], tmp[c*8:c*8+8])
	}
	for c := range 8 {
		for r := range 8 {
			col[r] = tmp[r*8+c]
		}
		fdct1D8(col[:], outCol[:])
		for r := range 8 {
			out[r*8+c] = outCol[r]
		}
	}
}

// fdctCol8F64Go 纯Go参考实现，对双精度矩阵执行8行逐列正向DCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func fdctCol8F64Go(args *fdctColF64Args) {
	stride := int(args.strideBytes >> 3)
	cols := int(args.cols)
	if cols <= 0 {
		return
	}
	unscaled := args.unscaled != 0
	src := unsafe.Slice(args.src, 8*stride)
	dst := unsafe.Slice(args.dst, 8*stride)
	var col, out [8]float64
	for c := range cols {
		for r := range 8 {
			col[r] = src[r*stride+c]
		}
		if unscaled {
			fdct1D8Unscaled(col[:], out[:])
		} else {
			fdct1D8(col[:], out[:])
		}
		for r := range 8 {
			dst[r*stride+c] = out[r]
		}
	}
}

// fdctCol16F64Go 纯Go参考实现，对双精度矩阵执行16行逐列正向DCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func fdctCol16F64Go(args *fdctColF64Args) {
	stride := int(args.strideBytes >> 3)
	cols := int(args.cols)
	if cols <= 0 {
		return
	}
	unscaled := args.unscaled != 0
	src := unsafe.Slice(args.src, 16*stride)
	dst := unsafe.Slice(args.dst, 16*stride)
	var col, out [16]float64
	for c := range cols {
		for r := range 16 {
			col[r] = src[r*stride+c]
		}
		fdct1D16F64(col[:], out[:], unscaled)
		for r := range 16 {
			dst[r*stride+c] = out[r]
		}
	}
}

// fdctCol32F64Go 纯Go参考实现，对双精度矩阵执行32行逐列正向DCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func fdctCol32F64Go(args *fdctColF64Args) {
	stride := int(args.strideBytes >> 3)
	cols := int(args.cols)
	if cols <= 0 {
		return
	}
	unscaled := args.unscaled != 0
	src := unsafe.Slice(args.src, 32*stride)
	dst := unsafe.Slice(args.dst, 32*stride)
	var col, out [32]float64
	for c := range cols {
		for r := range 32 {
			col[r] = src[r*stride+c]
		}
		fdct1D32F64(col[:], out[:], unscaled)
		for r := range 32 {
			dst[r*stride+c] = out[r]
		}
	}
}

// xybToLinearSRGBGo 纯Go参考实现，按单精度向量公式就地将XYB三通道切片转换为线性sRGB
// 入参: args 三通道切片指针、长度、偏置与已缩放Opsin逆矩阵参数结构体
func xybToLinearSRGBGo(args *xybRowArgs) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	xp := unsafe.Slice(args.x, n)
	yp := unsafe.Slice(args.y, n)
	bp := unsafe.Slice(args.b, n)
	cb0, cb1, cb2 := args.cb[0], args.cb[1], args.cb[2]
	b0, b1, b2 := args.bias[0], args.bias[1], args.bias[2]
	m00, m01, m02 := args.mat[0], args.mat[1], args.mat[2]
	m10, m11, m12 := args.mat[3], args.mat[4], args.mat[5]
	m20, m21, m22 := args.mat[6], args.mat[7], args.mat[8]
	_ = xp[n-1]
	_ = yp[n-1]
	_ = bp[n-1]
	for i := range n {
		x := xp[i]
		y := yp[i]
		b := bp[i]
		lg := (y + x) - cb0
		mg := (y - x) - cb1
		sg := b - cb2
		lm := (lg*lg)*lg + b0
		mm := (mg*mg)*mg + b1
		sm := (sg*sg)*sg + b2
		xp[i] = (m00*lm + m01*mm) + m02*sm
		yp[i] = (m10*lm + m11*mm) + m12*sm
		bp[i] = (m20*lm + m21*mm) + m22*sm
	}
}

// ycbcrToRGBGo 纯Go参考实现，按单精度向量公式就地将JXL Cb/Y/Cr切片转换为R/G/B
// 入参: args 三通道切片指针与长度参数结构体
func ycbcrToRGBGo(args *ycbcrRowArgs) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	cb := unsafe.Slice(args.cb, n)
	yp := unsafe.Slice(args.y, n)
	cr := unsafe.Slice(args.cr, n)
	const (
		bias = float32(128.0 / 255.0)
		kRcr = float32(1.402)
		kGcb = float32(0.34413628620102214)
		kGcr = float32(0.71413628620102214)
		kBcb = float32(1.772)
	)
	_ = cb[n-1]
	_ = yp[n-1]
	_ = cr[n-1]
	for i := range n {
		cbv := cb[i]
		yv := yp[i] + bias
		crv := cr[i]
		cb[i] = yv + kRcr*crv
		yp[i] = (yv - kGcb*cbv) - kGcr*crv
		cr[i] = yv + kBcb*cbv
	}
}

// srgbOETFSliceGo 纯Go参考实现，对单精度切片就地执行sRGB光电传递函数转换
// 入参: args 目标单精度切片指针与长度参数结构体
func srgbOETFSliceGo(args *srgbSliceArgs) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	linearToSRGBRange(unsafe.Slice(args.plane, n), getSRGBOETFTable())
}

// srgbEOTFSliceGo 纯Go参考实现，对单精度切片就地执行sRGB电光传递函数转换
// 入参: args 目标单精度切片指针与长度参数结构体
func srgbEOTFSliceGo(args *srgbSliceArgs) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	srgbToLinearRange(unsafe.Slice(args.plane, n), getSRGBEOTFTable())
}

// idct1D4F32 执行单精度4点归一化一维DCT-III逆变换
// 入参: in 长度为4的输入频率系数切片, out 长度为4的输出空间样本切片
func idct1D4F32(in, out []float32) {
	c := &idctSIMDConstF32.base
	x0, x1, x2, x3 := in[0], in[1], in[2], in[3]
	e0 := x0 + x2
	e1 := x0 - x2
	o0 := c[3]*x1 + c[4]*x3
	o1 := c[4]*x1 - c[3]*x3
	out[0] = e0 + o0
	out[3] = e0 - o0
	out[1] = e1 + o1
	out[2] = e1 - o1
}

// idctCol4F32Go 纯Go参考实现，对单精度矩阵执行4行逐列IDCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func idctCol4F32Go(args *idctColF32Args) {
	stride := int(args.strideBytes >> 2)
	cols := int(args.cols)
	if cols <= 0 {
		return
	}
	src := unsafe.Slice(args.src, 4*stride)
	dst := unsafe.Slice(args.dst, 4*stride)
	var col, out [4]float32
	for c := range cols {
		col[0] = src[c]
		col[1] = src[stride+c]
		col[2] = src[2*stride+c]
		col[3] = src[3*stride+c]
		idct1D4F32(col[:], out[:])
		dst[c] = out[0]
		dst[stride+c] = out[1]
		dst[2*stride+c] = out[2]
		dst[3*stride+c] = out[3]
	}
}

// idctCol8F32Go 纯Go参考实现，对单精度矩阵执行8行逐列IDCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func idctCol8F32Go(args *idctColF32Args) {
	stride := int(args.strideBytes >> 2)
	cols := int(args.cols)
	if cols <= 0 {
		return
	}
	src := unsafe.Slice(args.src, 8*stride)
	dst := unsafe.Slice(args.dst, 8*stride)
	var col, out [8]float32
	for c := range cols {
		for r := range 8 {
			col[r] = src[r*stride+c]
		}
		idct1D8F32(col[:], out[:])
		for r := range 8 {
			dst[r*stride+c] = out[r]
		}
	}
}

// packFloat32ToNRGBA8Go 纯Go参考实现，将单精度RGB(A)行精确量化打包为8位NRGBA字节行
// 入参: args 源通道指针、目标字节指针与像素数参数结构体
func packFloat32ToNRGBA8Go(args *packFloat32RowArgs) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	rp := unsafe.Slice(args.r, n)
	gp := unsafe.Slice(args.g, n)
	bp := unsafe.Slice(args.b, n)
	dst := unsafe.Slice(args.dst, n*4)
	_ = rp[n-1]
	_ = gp[n-1]
	_ = bp[n-1]
	_ = dst[n*4-1]
	if args.a != nil {
		ap := unsafe.Slice(args.a, n)
		_ = ap[n-1]
		for x := range n {
			o := x * 4
			dst[o] = floatToUint8(rp[x])
			dst[o+1] = floatToUint8(gp[x])
			dst[o+2] = floatToUint8(bp[x])
			dst[o+3] = floatToUint8(ap[x])
		}
		return
	}
	for x := range n {
		o := x * 4
		dst[o] = floatToUint8(rp[x])
		dst[o+1] = floatToUint8(gp[x])
		dst[o+2] = floatToUint8(bp[x])
		dst[o+3] = 255
	}
}

// packFloat32ToRGBA8Go 纯Go参考实现，将单精度预乘RGBA行精确量化并钳制打包为8位RGBA字节行
// 入参: args 源通道指针、目标字节指针与像素数参数结构体
func packFloat32ToRGBA8Go(args *packFloat32RowArgs) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	rp := unsafe.Slice(args.r, n)
	gp := unsafe.Slice(args.g, n)
	bp := unsafe.Slice(args.b, n)
	ap := unsafe.Slice(args.a, n)
	dst := unsafe.Slice(args.dst, n*4)
	_ = rp[n-1]
	_ = gp[n-1]
	_ = bp[n-1]
	_ = ap[n-1]
	_ = dst[n*4-1]
	for x := range n {
		o := x * 4
		av := floatToUint8(ap[x])
		dst[o] = min(floatToUint8(rp[x]), av)
		dst[o+1] = min(floatToUint8(gp[x]), av)
		dst[o+2] = min(floatToUint8(bp[x]), av)
		dst[o+3] = av
	}
}

// packFloat32ToGray8Go 纯Go参考实现，将单精度灰度行精确量化打包为8位Gray字节行
// 入参: args 源通道指针、目标字节指针与像素数参数结构体
func packFloat32ToGray8Go(args *packFloat32RowArgs) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	yp := unsafe.Slice(args.r, n)
	dst := unsafe.Slice(args.dst, n)
	_ = yp[n-1]
	_ = dst[n-1]
	for x := range n {
		dst[x] = floatToUint8(yp[x])
	}
}

// packFloat32ToNRGBA64Go 纯Go参考实现，将单精度RGB(A)行精确量化打包为大端16位NRGBA64或RGBA64字节行
// 入参: args 源通道指针、目标字节指针、像素数与预乘标志参数结构体
func packFloat32ToNRGBA64Go(args *packFloat32RowArgs) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	rp := unsafe.Slice(args.r, n)
	gp := unsafe.Slice(args.g, n)
	bp := unsafe.Slice(args.b, n)
	dst := unsafe.Slice(args.dst, n*8)
	_ = rp[n-1]
	_ = gp[n-1]
	_ = bp[n-1]
	_ = dst[n*8-1]
	if args.premul != 0 && args.a != nil {
		ap := unsafe.Slice(args.a, n)
		_ = ap[n-1]
		for x := range n {
			av := floatToUint16(ap[x])
			rv := min(floatToUint16(rp[x]), av)
			gv := min(floatToUint16(gp[x]), av)
			bv := min(floatToUint16(bp[x]), av)
			o := x * 8
			dst[o] = byte(rv >> 8)
			dst[o+1] = byte(rv)
			dst[o+2] = byte(gv >> 8)
			dst[o+3] = byte(gv)
			dst[o+4] = byte(bv >> 8)
			dst[o+5] = byte(bv)
			dst[o+6] = byte(av >> 8)
			dst[o+7] = byte(av)
		}
		return
	}
	if args.a != nil {
		ap := unsafe.Slice(args.a, n)
		_ = ap[n-1]
		for x := range n {
			rv := floatToUint16(rp[x])
			gv := floatToUint16(gp[x])
			bv := floatToUint16(bp[x])
			av := floatToUint16(ap[x])
			o := x * 8
			dst[o] = byte(rv >> 8)
			dst[o+1] = byte(rv)
			dst[o+2] = byte(gv >> 8)
			dst[o+3] = byte(gv)
			dst[o+4] = byte(bv >> 8)
			dst[o+5] = byte(bv)
			dst[o+6] = byte(av >> 8)
			dst[o+7] = byte(av)
		}
		return
	}
	for x := range n {
		rv := floatToUint16(rp[x])
		gv := floatToUint16(gp[x])
		bv := floatToUint16(bp[x])
		o := x * 8
		dst[o] = byte(rv >> 8)
		dst[o+1] = byte(rv)
		dst[o+2] = byte(gv >> 8)
		dst[o+3] = byte(gv)
		dst[o+4] = byte(bv >> 8)
		dst[o+5] = byte(bv)
		dst[o+6] = 0xff
		dst[o+7] = 0xff
	}
}

// packInt32ToNRGBA8Go 纯Go参考实现，将int32 RGB(A)行直接钳制打包为8位NRGBA或预乘RGBA字节行
// 入参: args 源整数通道指针、目标字节指针、像素数与预乘标志参数结构体
func packInt32ToNRGBA8Go(args *packInt32RowArgs) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	rp := unsafe.Slice(args.r, n)
	gp := unsafe.Slice(args.g, n)
	bp := unsafe.Slice(args.b, n)
	dst := unsafe.Slice(args.dst, n*4)
	_ = rp[n-1]
	_ = gp[n-1]
	_ = bp[n-1]
	_ = dst[n*4-1]
	if args.a != nil {
		ap := unsafe.Slice(args.a, n)
		_ = ap[n-1]
		if args.premul != 0 {
			for x := range n {
				av := clampInt32ToU8(ap[x])
				o := x * 4
				dst[o] = min(clampInt32ToU8(rp[x]), av)
				dst[o+1] = min(clampInt32ToU8(gp[x]), av)
				dst[o+2] = min(clampInt32ToU8(bp[x]), av)
				dst[o+3] = av
			}
			return
		}
		for x := range n {
			o := x * 4
			dst[o] = clampInt32ToU8(rp[x])
			dst[o+1] = clampInt32ToU8(gp[x])
			dst[o+2] = clampInt32ToU8(bp[x])
			dst[o+3] = clampInt32ToU8(ap[x])
		}
		return
	}
	for x := range n {
		o := x * 4
		dst[o] = clampInt32ToU8(rp[x])
		dst[o+1] = clampInt32ToU8(gp[x])
		dst[o+2] = clampInt32ToU8(bp[x])
		dst[o+3] = 255
	}
}

// scaleXYBPlanesGo 纯Go参考实现，按双精度精确公式就地执行XYB到ScaledXYB缩放
// 入参: args 三通道切片指针与长度参数结构体
func scaleXYBPlanesGo(args *scaleXYBArgs) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	xp := unsafe.Slice(args.x, n)
	yp := unsafe.Slice(args.y, n)
	bp := unsafe.Slice(args.b, n)
	_ = xp[n-1]
	_ = yp[n-1]
	_ = bp[n-1]
	for i := range n {
		xv := float64(xp[i])
		yv := float64(yp[i])
		bv := float64(bp[i])
		xp[i] = float32((xv + scaledXYBOffX) * scaledXYBMulX)
		yp[i] = float32((yv + scaledXYBOffY) * scaledXYBMulY)
		bp[i] = float32((bv - yv + scaledXYBOffB) * scaledXYBMulB)
	}
}

// unscaleXYBPlanesGo 纯Go参考实现，按双精度精确公式就地执行ScaledXYB到XYB反缩放
// 入参: args 三通道切片指针与长度参数结构体
func unscaleXYBPlanesGo(args *scaleXYBArgs) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	xp := unsafe.Slice(args.x, n)
	yp := unsafe.Slice(args.y, n)
	bp := unsafe.Slice(args.b, n)
	_ = xp[n-1]
	_ = yp[n-1]
	_ = bp[n-1]
	for i := range n {
		xv := float64(xp[i])*invScaledXYBMulX - scaledXYBOffX
		yv := float64(yp[i])*invScaledXYBMulY - scaledXYBOffY
		bv := float64(bp[i])*invScaledXYBMulB - scaledXYBOffB + yv
		xp[i] = float32(xv)
		yp[i] = float32(yv)
		bp[i] = float32(bv)
	}
}

// upsampleH2xRowGo 纯Go参考实现，对单行中段像素执行0.25/0.75双抽头水平2倍上采样
// 入参: args 源中段指针、目标指针与中段源像素数参数结构体
func upsampleH2xRowGo(args *upsampleH2xRowArgs) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	src := unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.src), -4)), n+2)
	dst := unsafe.Slice(args.dst, n*2)
	_ = src[n+1]
	_ = dst[n*2-1]
	for i := range n {
		a := src[i]
		b := src[i+1]
		c := src[i+2]
		dst[i*2] = 0.25*a + 0.75*b
		dst[i*2+1] = 0.75*b + 0.25*c
	}
}

// upsampleV2xRowGo 纯Go参考实现，对三行输入执行0.25/0.75双抽头垂直2倍上采样并写出双行
// 入参: args 上中下三源行指针、目标双行指针与宽度参数结构体
func upsampleV2xRowGo(args *upsampleV2xRowArgs) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	rA := unsafe.Slice(args.rA, n)
	rB := unsafe.Slice(args.rB, n)
	rC := unsafe.Slice(args.rC, n)
	_ = rA[n-1]
	_ = rB[n-1]
	_ = rC[n-1]
	if args.d0 != nil && args.d1 != nil {
		d0 := unsafe.Slice(args.d0, n)
		d1 := unsafe.Slice(args.d1, n)
		_ = d0[n-1]
		_ = d1[n-1]
		for x := range n {
			b := rB[x]
			d0[x] = 0.25*rA[x] + 0.75*b
			d1[x] = 0.75*b + 0.25*rC[x]
		}
		return
	}
	if args.d0 != nil {
		d0 := unsafe.Slice(args.d0, n)
		_ = d0[n-1]
		for x := range n {
			d0[x] = 0.25*rA[x] + 0.75*rB[x]
		}
		return
	}
	if args.d1 != nil {
		d1 := unsafe.Slice(args.d1, n)
		_ = d1[n-1]
		for x := range n {
			d1[x] = 0.75*rB[x] + 0.25*rC[x]
		}
	}
}

// inverseRCTGo 纯Go参考实现，执行无溢出精确Modular可逆颜色逆变换与通道置换
// 入参: args 输入三通道、输出三通道、像素数与变换类型参数结构体
func inverseRCTGo(args *inverseRCTArgs) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	c0 := unsafe.Slice(args.c0, n)
	c1 := unsafe.Slice(args.c1, n)
	c2 := unsafe.Slice(args.c2, n)
	o0 := unsafe.Slice(args.o0, n)
	o1 := unsafe.Slice(args.o1, n)
	o2 := unsafe.Slice(args.o2, n)
	_ = c0[n-1]
	_ = c1[n-1]
	_ = c2[n-1]
	_ = o0[n-1]
	_ = o1[n-1]
	_ = o2[n-1]
	switch args.typ {
	case 0:
		for i := range n {
			a, b, c := c0[i], c1[i], c2[i]
			o0[i], o1[i], o2[i] = a, b, c
		}
	case 1:
		for i := range n {
			a, b, c := c0[i], c1[i], c2[i]
			o0[i], o1[i], o2[i] = a, b, c+a
		}
	case 2:
		for i := range n {
			a, b, c := c0[i], c1[i], c2[i]
			o0[i], o1[i], o2[i] = a, b+a, c
		}
	case 3:
		for i := range n {
			a, b, c := c0[i], c1[i], c2[i]
			o0[i], o1[i], o2[i] = a, b+a, c+a
		}
	case 4:
		for i := range n {
			a, b, c := c0[i], c1[i], c2[i]
			avg := (a & c) + ((a ^ c) >> 1)
			o0[i], o1[i], o2[i] = a, b+avg, c
		}
	case 5:
		for i := range n {
			a, b, c := c0[i], c1[i], c2[i]
			o0[i], o1[i], o2[i] = a, b+a+(c>>1), c+a
		}
	case 6:
		for i := range n {
			a, b, c := c0[i], c1[i], c2[i]
			tmp := a - (c >> 1)
			e := c + tmp
			f := tmp - (b >> 1)
			d := f + b
			o0[i], o1[i], o2[i] = d, e, f
		}
	}
}

// linearSRGBToXYBGo 纯Go参考实现，按双精度精确公式将线性sRGB三通道切片转换为XYB切片
// 入参: args 输入输出通道指针、长度、缩放矩阵与偏置参数结构体
func linearSRGBToXYBGo(args *linearSRGBToXYBArgs) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	rp := unsafe.Slice(args.r, n)
	gp := unsafe.Slice(args.g, n)
	bp := unsafe.Slice(args.b, n)
	xp := unsafe.Slice(args.xOut, n)
	yp := unsafe.Slice(args.yOut, n)
	bo := unsafe.Slice(args.bOut, n)
	m := args.mat
	b0, b1, b2 := args.bias[0], args.bias[1], args.bias[2]
	cb0, cb1, cb2 := args.cb[0], args.cb[1], args.cb[2]
	_ = rp[n-1]
	_ = gp[n-1]
	_ = bp[n-1]
	_ = xp[n-1]
	_ = yp[n-1]
	_ = bo[n-1]
	for i := range n {
		r := float64(rp[i])
		g := float64(gp[i])
		b := float64(bp[i])
		lm := m[0]*r + m[1]*g + m[2]*b - b0
		mm := m[3]*r + m[4]*g + m[5]*b - b1
		sm := m[6]*r + m[7]*g + m[8]*b - b2
		lg := math.Cbrt(lm) + cb0
		mg := math.Cbrt(mm) + cb1
		sg := math.Cbrt(sm) + cb2
		xp[i] = float32(0.5 * (lg - mg))
		yp[i] = float32(0.5 * (lg + mg))
		bo[i] = float32(sg)
	}
}

// rgbToYCbCrGo 纯Go参考实现，按双精度精确公式将RGB切片转换为JXL Cb、Y、Cr切片
// 入参: args 输入RGB指针、输出Cb/Y/Cr指针与长度参数结构体
func rgbToYCbCrGo(args *rgbToYCbCrArgs) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	const bias = 128.0 / 255.0
	rp := unsafe.Slice(args.r, n)
	gp := unsafe.Slice(args.g, n)
	bp := unsafe.Slice(args.b, n)
	cb := unsafe.Slice(args.cb, n)
	yp := unsafe.Slice(args.y, n)
	cr := unsafe.Slice(args.cr, n)
	_ = rp[n-1]
	_ = gp[n-1]
	_ = bp[n-1]
	_ = cb[n-1]
	_ = yp[n-1]
	_ = cr[n-1]
	for i := range n {
		r := float64(rp[i])
		g := float64(gp[i])
		b := float64(bp[i])
		yp[i] = float32(0.299*r + 0.587*g + 0.114*b - bias)
		cb[i] = float32(-0.1687358916478555*r - 0.3312641083521445*g + 0.5*b)
		cr[i] = float32(0.5*r - 0.4186875891583452*g - 0.0813124108416548*b)
	}
}

// vertFSqueezeAvgRowGo 纯Go参考实现，按64位精确整数公式计算垂直正向Squeeze单行均值
// 入参: args 两源行指针、目标均值行指针与宽度参数结构体
func vertFSqueezeAvgRowGo(args *vertFSqueezeAvgRowArgs) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	s0 := unsafe.Slice(args.s0, n)
	s1 := unsafe.Slice(args.s1, n)
	r1 := unsafe.Slice(args.r1, n)
	_ = s0[n-1]
	_ = s1[n-1]
	_ = r1[n-1]
	for x := range n {
		first := int64(s0[x])
		second := int64(s1[x])
		diff := first - second
		r1[x] = int32(first - diff/2)
	}
}

// vertFSqueezeResRowGo 纯Go参考实现，按64位精确整数公式计算垂直正向Squeeze单行残差
// 入参: args 两源行、当前均值、下一均值、上方源行与目标残差行指针参数结构体
func vertFSqueezeResRowGo(args *vertFSqueezeResRowArgs) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	s0 := unsafe.Slice(args.s0, n)
	s1 := unsafe.Slice(args.s1, n)
	r1 := unsafe.Slice(args.r1, n)
	r1Next := unsafe.Slice(args.r1Next, n)
	top := unsafe.Slice(args.top, n)
	r2 := unsafe.Slice(args.r2, n)
	_ = s0[n-1]
	_ = s1[n-1]
	_ = r1[n-1]
	_ = r1Next[n-1]
	_ = top[n-1]
	_ = r2[n-1]
	for x := range n {
		first := int64(s0[x])
		second := int64(s1[x])
		r2[x] = int32((first - second) - squeezeTendency(int64(top[x]), int64(r1[x]), int64(r1Next[x])))
	}
}

// horizFSqueezeAvgRowGo 纯Go参考实现，按64位精确整数公式计算水平正向Squeeze单行均值
// 入参: args 源行指针、目标均值行指针与残差宽度参数结构体
func horizFSqueezeAvgRowGo(args *horizFSqueezeAvgRowArgs) {
	w2 := int(args.w2)
	if w2 <= 0 {
		return
	}
	src := unsafe.Slice(args.src, w2*2)
	r1 := unsafe.Slice(args.r1, w2)
	_ = src[w2*2-1]
	_ = r1[w2-1]
	for x := range w2 {
		first := int64(src[x<<1])
		second := int64(src[(x<<1)+1])
		diff := first - second
		r1[x] = int32(first - diff/2)
	}
}

// horizFSqueezeResRowGo 纯Go参考实现，按64位精确整数公式计算水平正向Squeeze内区单行残差
// 入参: args 源行内区起始指针、均值行内区起始指针、目标残差指针与元素数量参数结构体
func horizFSqueezeResRowGo(args *horizFSqueezeResRowArgs) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	src := unsafe.Slice((*int32)(unsafe.Add(unsafe.Pointer(args.src), -4)), n*2+1)
	r1 := unsafe.Slice(args.r1, n+1)
	r2 := unsafe.Slice(args.r2, n)
	_ = src[n*2]
	_ = r1[n]
	_ = r2[n-1]
	for x := range n {
		left := int64(src[x<<1])
		first := int64(src[(x<<1)+1])
		second := int64(src[(x<<1)+2])
		r2[x] = int32((first - second) - squeezeTendency(left, int64(r1[x]), int64(r1[x+1])))
	}
}

// vertISqueezeRowGo 纯Go参考实现，对单行执行垂直逆Squeeze趋势预测与双行重建
// 入参: args 均值行、残差行、下均值行、上重建行、双目标行指针与宽度参数结构体
func vertISqueezeRowGo(args *vertISqueezeRowArgs) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	r1 := unsafe.Slice(args.r1, n)
	r2 := unsafe.Slice(args.r2, n)
	r1Next := unsafe.Slice(args.r1Next, n)
	roTop := unsafe.Slice(args.roTop, n)
	ro0 := unsafe.Slice(args.ro0, n)
	ro1 := unsafe.Slice(args.ro1, n)
	_ = r1[n-1]
	_ = r2[n-1]
	_ = r1Next[n-1]
	_ = roTop[n-1]
	_ = ro0[n-1]
	_ = ro1[n-1]
	for x := range n {
		avg := int64(r1[x])
		diff := int64(r2[x]) + squeezeTendency(int64(roTop[x]), avg, int64(r1Next[x]))
		first := avg + diff/2
		ro0[x] = int32(first)
		ro1[x] = int32(first - diff)
	}
}

// buildIDCTLeeLargeConstF32 静态构建64、128与256点单精度Lee分解IDCT旋转常量表
// 返回: idctLeeLargeConstF32 填充完成的大尺寸单精度常量表结构
func buildIDCTLeeLargeConstF32() idctLeeLargeConstF32 {
	var c idctLeeLargeConstF32
	for k := range 32 {
		v := 0.5 / math.Cos(math.Pi*(float64(k)+0.5)/64.0)
		c.sec64[k] = float32(v)
		c.s2Sec64[k] = float32(math.Sqrt2 * v)
	}
	for k := range 64 {
		v := 0.5 / math.Cos(math.Pi*(float64(k)+0.5)/128.0)
		c.sec128[k] = float32(v)
		c.s2Sec128[k] = float32(math.Sqrt2 * v)
	}
	for k := range 128 {
		v := 0.5 / math.Cos(math.Pi*(float64(k)+0.5)/256.0)
		c.sec256[k] = float32(v)
		c.s2Sec256[k] = float32(math.Sqrt2 * v)
	}
	return c
}

// idctLeeSplitF32Go 纯Go参考实现，对单精度2*half行矩阵按列执行Lee偶奇行分解
// 入参: args 源矩阵指针、偶奇目标指针、半行数与列数参数结构体
func idctLeeSplitF32Go(args *idctLeeSplitF32Args) {
	half := int(args.half)
	cols := int(args.cols)
	if half <= 0 || cols <= 0 {
		return
	}
	src := unsafe.Slice(args.src, 2*half*cols)
	ev := unsafe.Slice(args.ev, half*cols)
	od := unsafe.Slice(args.od, half*cols)
	copy(ev[:cols], src[:cols])
	copy(od[:cols], src[cols:2*cols])
	for r := 1; r < half; r++ {
		copy(ev[r*cols:(r+1)*cols], src[2*r*cols:(2*r+1)*cols])
		sPrev := src[(2*r-1)*cols : 2*r*cols]
		sNext := src[(2*r+1)*cols : (2*r+2)*cols]
		dRow := od[r*cols : (r+1)*cols]
		_ = sPrev[cols-1]
		_ = sNext[cols-1]
		_ = dRow[cols-1]
		for c := range cols {
			dRow[c] = sPrev[c] + sNext[c]
		}
	}
}

// idctLeeMergeF32Go 纯Go参考实现，对单精度偶奇半矩阵按列执行Lee蝶形合并
// 入参: args 偶奇输入指针、目标矩阵指针、余弦倒数表、半行数与列数参数结构体
func idctLeeMergeF32Go(args *idctLeeMergeF32Args) {
	half := int(args.half)
	cols := int(args.cols)
	if half <= 0 || cols <= 0 {
		return
	}
	ev := unsafe.Slice(args.ev, half*cols)
	od := unsafe.Slice(args.od, half*cols)
	dst := unsafe.Slice(args.dst, 2*half*cols)
	sec := unsafe.Slice(args.sec, half)
	for r := range half {
		s := sec[r]
		eRow := ev[r*cols : (r+1)*cols]
		oRow := od[r*cols : (r+1)*cols]
		dTop := dst[r*cols : (r+1)*cols]
		dBot := dst[(2*half-1-r)*cols : (2*half-r)*cols]
		_ = eRow[cols-1]
		_ = oRow[cols-1]
		_ = dTop[cols-1]
		_ = dBot[cols-1]
		for c := range cols {
			u := eRow[c]
			v := oRow[c] * s
			dTop[c] = u + v
			dBot[c] = u - v
		}
	}
}

// upsample5x5RowGo 纯Go参考实现，对单源行内区连续源像素执行5x5单精度非可分离卷积与局部极值钳位
// 入参: args 5源行内区指针、目标指针、展平核表、目标字节跨度、源像素数、上采样倍率与输出行数参数结构体
func upsample5x5RowGo(args *upsample5x5RowArgs) {
	nSrc := int(args.nSrc)
	k := int(args.factor)
	dstRows := int(args.dstRows)
	if nSrc <= 0 || dstRows <= 0 || (k != 2 && k != 4 && k != 8) {
		return
	}
	dstStride := int(args.dstStride >> 2)
	var sRows [5][]float32
	for dy := range 5 {
		base := unsafe.Add(unsafe.Pointer(args.rows[dy]), -8)
		sRows[dy] = unsafe.Slice((*float32)(base), nSrc+4)
	}
	kern := unsafe.Slice(args.kern, dstRows*25*k)
	dst := unsafe.Slice(args.dst, (dstRows-1)*dstStride+nSrc*k)
	var win [25]float32
	for i := range nSrc {
		minV := sRows[0][i]
		maxV := minV
		for dy := range 5 {
			r := sRows[dy][i : i+5]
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
		baseX := i * k
		for ky := range dstRows {
			kRow := kern[ky*25*k:]
			dRow := dst[ky*dstStride+baseX:]
			for kx := range k {
				var sum float32
				for m := range 25 {
					sum += win[m] * kRow[m*k+kx]
				}
				if sum < minV {
					sum = minV
				} else if sum > maxV {
					sum = maxV
				}
				dRow[kx] = sum
			}
		}
	}
}

// applyMat3RowGo 纯Go参考实现，以双精度计算就地对三通道浮点切片执行3x3矩阵乘
// 入参: args 三通道切片指针、像素数与3x3双精度矩阵参数结构体
func applyMat3RowGo(args *mat3RowArgs) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	r := unsafe.Slice(args.r, n)
	g := unsafe.Slice(args.g, n)
	b := unsafe.Slice(args.b, n)
	m := args.mat
	_ = r[n-1]
	_ = g[n-1]
	_ = b[n-1]
	for i := range n {
		rv := float64(r[i])
		gv := float64(g[i])
		bv := float64(b[i])
		r[i] = float32(m[0]*rv + m[1]*gv + m[2]*bv)
		g[i] = float32(m[3]*rv + m[4]*gv + m[5]*bv)
		b[i] = float32(m[6]*rv + m[7]*gv + m[8]*bv)
	}
}

// mergeLinearGrayRowGo 纯Go参考实现，以双精度加权将线性RGB三通道就地合并至首通道灰度
// 入参: args 三通道切片指针与像素数参数结构体
func mergeLinearGrayRowGo(args *mergeLinearGrayArgs) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	r := unsafe.Slice(args.r, n)
	g := unsafe.Slice(args.g, n)
	b := unsafe.Slice(args.b, n)
	_ = r[n-1]
	_ = g[n-1]
	_ = b[n-1]
	for i := range n {
		r[i] = float32(linearGraySIMDConsts[0]*float64(r[i]) + linearGraySIMDConsts[1]*float64(g[i]) + linearGraySIMDConsts[2]*float64(b[i]))
	}
}

// epfSADHorizVert1ChGo 纯Go参考实现，计算单通道单行水平与垂直相邻加权SAD
// 入参: args 源行指针、目标H/V行指针、长度与单通道总权重参数结构体
func epfSADHorizVert1ChGo(args *epfSADHV1ChArgs) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	pC := unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.pC), -4)), n+1)
	h := unsafe.Slice(args.h, n)
	sSum := args.sSum
	_ = pC[n]
	_ = h[n-1]
	if args.v == nil {
		for x := range n {
			h[x] = absf32(pC[x+1]-pC[x]) * sSum
		}
		return
	}
	pM := unsafe.Slice(args.pM, n)
	v := unsafe.Slice(args.v, n)
	_ = pM[n-1]
	_ = v[n-1]
	for x := range n {
		c := pC[x+1]
		h[x] = absf32(c-pC[x]) * sSum
		v[x] = absf32(c-pM[x]) * sSum
	}
}

// epfStep0Row1ChGo 纯Go参考实现，执行单通道EPF Step0单行12邻域5点十字SAD滤波
// 入参: args 7行源指针表、逆强度表、输出行指针、邻域偏移表与像素数参数结构体
func epfStep0Row1ChGo(args *epfStep0Row1ChArgs) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	var rows [7][]float32
	for k := range 7 {
		rows[k] = unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.p[k]), -12)), n+6)
	}
	inv := unsafe.Slice(args.inv, n)
	dst := unsafe.Slice(args.o, n)
	rM, rC, rP := rows[2], rows[3], rows[4]
	_ = inv[n-1]
	_ = dst[n-1]
	for x := range n {
		iv := inv[x]
		i := x + 3
		ac := rC[i]
		if !(iv < float32(math.MaxFloat32)) {
			dst[x] = ac
			continue
		}
		al, ar, au, ad := rC[i-1], rC[i+1], rM[i], rP[i]
		sumW := float32(1.0)
		sum0 := ac
		for k := range 12 {
			ry := int(args.offsets[k][0])
			dx := int(args.offsets[k][1] >> 2)
			j := i + dx
			rr := rows[ry]
			d0 := ((absf32(ac-rr[j]) + absf32(al-rr[j-1])) + (absf32(ar-rr[j+1]) + absf32(au-rows[ry-1][j]))) + absf32(ad-rows[ry+1][j])
			if wt := 1.0 - d0*iv; wt > 0 {
				sumW += wt
				sum0 += rr[j] * wt
			}
		}
		dst[x] = sum0 / sumW
	}
}

// epfStep1Row1ChGo 纯Go参考实现，基于预计算水平与垂直加权SAD执行单通道EPF Step1单行滤波
// 入参: args 源行指针、H/V行指针、逆强度表、输出行指针与像素数参数结构体
func epfStep1Row1ChGo(args *epfStep1Row1ChArgs) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	pM := unsafe.Slice(args.pM, n)
	pC := unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.pC), -4)), n+2)
	pP := unsafe.Slice(args.pP, n)
	hM := unsafe.Slice(args.hM, n+1)
	hC := unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.hC), -4)), n+3)
	hP := unsafe.Slice(args.hP, n+1)
	vM := unsafe.Slice(args.vM, n)
	vC := unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.vC), -4)), n+2)
	vP1 := unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.vP1), -4)), n+2)
	vP2 := unsafe.Slice(args.vP2, n)
	inv := unsafe.Slice(args.inv, n)
	dst := unsafe.Slice(args.o, n)
	_ = inv[n-1]
	_ = dst[n-1]
	for x := range n {
		iv := inv[x]
		a0 := pC[x+1]
		if !(iv < float32(math.MaxFloat32)) {
			dst[x] = a0
			continue
		}
		sumW := float32(1.0)
		sum0 := a0
		dL := ((hC[x+1] + hC[x]) + hC[x+2]) + (hM[x] + hP[x])
		if wt := 1.0 - dL*iv; wt > 0 {
			sumW += wt
			sum0 += pC[x] * wt
		}
		dR := ((hC[x+2] + hC[x+1]) + hC[x+3]) + (hM[x+1] + hP[x+1])
		if wt := 1.0 - dR*iv; wt > 0 {
			sumW += wt
			sum0 += pC[x+2] * wt
		}
		dU := ((vC[x+1] + vC[x]) + vC[x+2]) + (vM[x] + vP1[x+1])
		if wt := 1.0 - dU*iv; wt > 0 {
			sumW += wt
			sum0 += pM[x] * wt
		}
		dD := ((vP1[x+1] + vP1[x]) + vP1[x+2]) + (vC[x+1] + vP2[x])
		if wt := 1.0 - dD*iv; wt > 0 {
			sumW += wt
			sum0 += pP[x] * wt
		}
		dst[x] = sum0 / sumW
	}
}

// epfStep2Row1ChGo 纯Go参考实现，执行单通道EPF Step2单行4点单点SAD滤波
// 入参: args 源行指针、逆强度表、输出行指针与像素数参数结构体
func epfStep2Row1ChGo(args *epfStep2Row1ChArgs) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	pM := unsafe.Slice(args.pM, n)
	pC := unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.pC), -4)), n+2)
	pP := unsafe.Slice(args.pP, n)
	inv := unsafe.Slice(args.inv, n)
	dst := unsafe.Slice(args.o, n)
	_ = inv[n-1]
	_ = dst[n-1]
	for x := range n {
		iv := inv[x]
		a0 := pC[x+1]
		if !(iv < float32(math.MaxFloat32)) {
			dst[x] = a0
			continue
		}
		sumW := float32(1.0)
		sum0 := a0
		if wt := 1.0 - absf32(a0-pC[x])*iv; wt > 0 {
			sumW += wt
			sum0 += pC[x] * wt
		}
		if wt := 1.0 - absf32(a0-pC[x+2])*iv; wt > 0 {
			sumW += wt
			sum0 += pC[x+2] * wt
		}
		if wt := 1.0 - absf32(a0-pM[x])*iv; wt > 0 {
			sumW += wt
			sum0 += pM[x] * wt
		}
		if wt := 1.0 - absf32(a0-pP[x])*iv; wt > 0 {
			sumW += wt
			sum0 += pP[x] * wt
		}
		dst[x] = sum0 / sumW
	}
}

// mat3F64InPlaceGo 纯Go参考实现，就地对双精度三通道切片执行3x3矩阵乘
// 入参: args 双精度三通道指针、元素数与3x3双精度矩阵参数结构体
func mat3F64InPlaceGo(args *mat3F64Args) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	x := unsafe.Slice(args.x, n)
	y := unsafe.Slice(args.y, n)
	z := unsafe.Slice(args.z, n)
	m := args.mat
	_ = x[n-1]
	_ = y[n-1]
	_ = z[n-1]
	for i := range n {
		vx, vy, vz := x[i], y[i], z[i]
		x[i] = (m[0]*vx + m[1]*vy) + m[2]*vz
		y[i] = (m[3]*vx + m[4]*vy) + m[5]*vz
		z[i] = (m[6]*vx + m[7]*vy) + m[8]*vz
	}
}

// mat3F32ToF64Go 纯Go参考实现，将单精度三通道经双精度3x3矩阵乘写入双精度三通道
// 入参: args 单精度源通道、双精度目标通道、元素数与3x3双精度矩阵参数结构体
func mat3F32ToF64Go(args *mat3F32ToF64Args) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	r := unsafe.Slice(args.r, n)
	g := unsafe.Slice(args.g, n)
	b := unsafe.Slice(args.b, n)
	x := unsafe.Slice(args.x, n)
	y := unsafe.Slice(args.y, n)
	z := unsafe.Slice(args.z, n)
	m := args.mat
	_ = r[n-1]
	_ = g[n-1]
	_ = b[n-1]
	_ = x[n-1]
	_ = y[n-1]
	_ = z[n-1]
	for i := range n {
		vr, vg, vb := float64(r[i]), float64(g[i]), float64(b[i])
		x[i] = (m[0]*vr + m[1]*vg) + m[2]*vb
		y[i] = (m[3]*vr + m[4]*vg) + m[5]*vb
		z[i] = (m[6]*vr + m[7]*vg) + m[8]*vb
	}
}

// mat3F64ToF32Go 纯Go参考实现，将双精度三通道经双精度3x3矩阵乘写入单精度三通道
// 入参: args 双精度源通道、单精度目标通道、元素数与3x3双精度矩阵参数结构体
func mat3F64ToF32Go(args *mat3F64ToF32Args) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	x := unsafe.Slice(args.x, n)
	y := unsafe.Slice(args.y, n)
	z := unsafe.Slice(args.z, n)
	r := unsafe.Slice(args.r, n)
	g := unsafe.Slice(args.g, n)
	b := unsafe.Slice(args.b, n)
	m := args.mat
	_ = x[n-1]
	_ = y[n-1]
	_ = z[n-1]
	_ = r[n-1]
	_ = g[n-1]
	_ = b[n-1]
	for i := range n {
		vx, vy, vz := x[i], y[i], z[i]
		r[i] = float32((m[0]*vx + m[1]*vy) + m[2]*vz)
		g[i] = float32((m[3]*vx + m[4]*vy) + m[5]*vz)
		b[i] = float32((m[6]*vx + m[7]*vy) + m[8]*vz)
	}
}

// clut3DTetraF64Go 纯Go参考实现，对三维ICC查找表执行批量四面体插值
// 入参: args 输入输出通道指针、CLUT表指针、网格尺寸与步长参数结构体
func clut3DTetraF64Go(args *clut3DF64Args) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	in0 := unsafe.Slice(args.in0, n)
	in1 := unsafe.Slice(args.in1, n)
	in2 := unsafe.Slice(args.in2, n)
	out0 := unsafe.Slice(args.out0, n)
	out1 := unsafe.Slice(args.out1, n)
	out2 := unsafe.Slice(args.out2, n)
	var out3 []float64
	if args.outCh == 4 {
		out3 = unsafe.Slice(args.out3, n)
	}
	g0, g1, g2 := int(args.g0), int(args.g1), int(args.g2)
	s0, s1, s2 := int(args.s0), int(args.s1), int(args.s2)
	outCh := int(args.outCh)
	clut := unsafe.Slice(args.clut, g0*g1*g2*outCh)
	f0Max, f1Max, f2Max := float64(g0-1), float64(g1-1), float64(g2-1)
	for i := range n {
		v0, v1, v2 := in0[i], in1[i], in2[i]
		if !(v0 >= 0) {
			v0 = 0
		} else if v0 > 1 {
			v0 = 1
		}
		if !(v1 >= 0) {
			v1 = 0
		} else if v1 > 1 {
			v1 = 1
		}
		if !(v2 >= 0) {
			v2 = 0
		} else if v2 > 1 {
			v2 = 1
		}
		x0, x1, x2 := v0*f0Max, v1*f1Max, v2*f2Max
		i0, i1, i2 := min(int(math.Floor(x0)), g0-1), min(int(math.Floor(x1)), g1-1), min(int(math.Floor(x2)), g2-1)
		fx, fy, fz := x0-float64(i0), x1-float64(i1), x2-float64(i2)
		dx, dy, dz := 0, 0, 0
		if i0 < g0-1 {
			dx = s0
		}
		if i1 < g1-1 {
			dy = s1
		}
		if i2 < g2-1 {
			dz = s2
		}
		base := i0*s0 + i1*s1 + i2*s2
		fMax, fMid, fMin := fx, fy, fz
		dMax, dMid, dMin := dx, dy, dz
		if fMax < fMid {
			fMax, fMid = fMid, fMax
			dMax, dMid = dMid, dMax
		}
		if fMid < fMin {
			fMid, fMin = fMin, fMid
			dMid, dMin = dMin, dMid
		}
		if fMax < fMid {
			fMax, fMid = fMid, fMax
			dMax, dMid = dMid, dMax
		}
		w0, w1, w2, w3 := 1.0-fMax, fMax-fMid, fMid-fMin, fMin
		o1, o2, o3 := dMax, dMax+dMid, dx+dy+dz
		out0[i] = ((clut[base]*w0 + clut[base+o1]*w1) + clut[base+o2]*w2) + clut[base+o3]*w3
		out1[i] = ((clut[base+1]*w0 + clut[base+o1+1]*w1) + clut[base+o2+1]*w2) + clut[base+o3+1]*w3
		out2[i] = ((clut[base+2]*w0 + clut[base+o1+2]*w1) + clut[base+o2+2]*w2) + clut[base+o3+2]*w3
		if outCh == 4 {
			out3[i] = ((clut[base+3]*w0 + clut[base+o1+3]*w1) + clut[base+o2+3]*w2) + clut[base+o3+3]*w3
		}
	}
}

// clut4DF64Go 纯Go参考实现，对四维ICC查找表执行批量四线性张量积插值
// 入参: args 四输入三或四输出通道指针、CLUT表指针、网格尺寸与步长参数结构体
func clut4DF64Go(args *clut4DF64Args) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	in0 := unsafe.Slice(args.in0, n)
	in1 := unsafe.Slice(args.in1, n)
	in2 := unsafe.Slice(args.in2, n)
	in3 := unsafe.Slice(args.in3, n)
	out0 := unsafe.Slice(args.out0, n)
	out1 := unsafe.Slice(args.out1, n)
	out2 := unsafe.Slice(args.out2, n)
	var out3 []float64
	if args.outCh == 4 {
		out3 = unsafe.Slice(args.out3, n)
	}
	g0, g1, g2, g3 := int(args.g0), int(args.g1), int(args.g2), int(args.g3)
	s0, s1, s2, s3 := int(args.s0), int(args.s1), int(args.s2), int(args.s3)
	outCh := int(args.outCh)
	clut := unsafe.Slice(args.clut, g0*g1*g2*g3*outCh)
	m0, m1, m2, m3 := float64(g0-1), float64(g1-1), float64(g2-1), float64(g3-1)
	for i := range n {
		v0, v1, v2, v3 := in0[i], in1[i], in2[i], in3[i]
		if !(v0 >= 0) {
			v0 = 0
		} else if v0 > 1 {
			v0 = 1
		}
		if !(v1 >= 0) {
			v1 = 0
		} else if v1 > 1 {
			v1 = 1
		}
		if !(v2 >= 0) {
			v2 = 0
		} else if v2 > 1 {
			v2 = 1
		}
		if !(v3 >= 0) {
			v3 = 0
		} else if v3 > 1 {
			v3 = 1
		}
		x0, x1, x2, x3 := v0*m0, v1*m1, v2*m2, v3*m3
		i0, i1, i2, i3 := min(int(math.Floor(x0)), g0-1), min(int(math.Floor(x1)), g1-1), min(int(math.Floor(x2)), g2-1), min(int(math.Floor(x3)), g3-1)
		f0, f1, f2, f3 := x0-float64(i0), x1-float64(i1), x2-float64(i2), x3-float64(i3)
		u0, u1, u2, u3 := 1.0-f0, 1.0-f1, 1.0-f2, 1.0-f3
		d0, d1, d2, d3 := 0, 0, 0, 0
		if i0 < g0-1 {
			d0 = s0
		}
		if i1 < g1-1 {
			d1 = s1
		}
		if i2 < g2-1 {
			d2 = s2
		}
		if i3 < g3-1 {
			d3 = s3
		}
		base := i0*s0 + i1*s1 + i2*s2 + i3*s3
		p00, p01, p10, p11 := base, base+d1, base+d0, base+d0+d1
		for c := range outCh {
			c00 := (clut[p00+c]*u3+clut[p00+d3+c]*f3)*u2 + (clut[p00+d2+c]*u3+clut[p00+d2+d3+c]*f3)*f2
			c01 := (clut[p01+c]*u3+clut[p01+d3+c]*f3)*u2 + (clut[p01+d2+c]*u3+clut[p01+d2+d3+c]*f3)*f2
			c10 := (clut[p10+c]*u3+clut[p10+d3+c]*f3)*u2 + (clut[p10+d2+c]*u3+clut[p10+d2+d3+c]*f3)*f2
			c11 := (clut[p11+c]*u3+clut[p11+d3+c]*f3)*u2 + (clut[p11+d2+c]*u3+clut[p11+d2+d3+c]*f3)*f2
			res := (c00*u1+c01*f1)*u0 + (c10*u1+c11*f1)*f0
			switch c {
			case 0:
				out0[i] = res
			case 1:
				out1[i] = res
			case 2:
				out2[i] = res
			case 3:
				out3[i] = res
			}
		}
	}
}

// xybToSRGBFusedGo 纯Go参考实现，单趟执行XYB至线性sRGB与sRGB光电传递函数转换
// 入参: args 三通道切片指针、长度、偏置与已缩放Opsin逆矩阵参数结构体
func xybToSRGBFusedGo(args *xybRowArgs) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	xybToLinearSRGBGo(args)
	tab := getSRGBOETFTable()
	linearToSRGBRange(unsafe.Slice(args.x, n), tab)
	linearToSRGBRange(unsafe.Slice(args.y, n), tab)
	linearToSRGBRange(unsafe.Slice(args.b, n), tab)
}

// fdctCol4F64Go 纯Go参考实现，对双精度矩阵执行4行逐列正向DCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func fdctCol4F64Go(args *fdctColF64Args) {
	stride := int(args.strideBytes >> 3)
	cols := int(args.cols)
	if cols <= 0 {
		return
	}
	unscaled := args.unscaled != 0
	src := unsafe.Slice(args.src, 4*stride)
	dst := unsafe.Slice(args.dst, 4*stride)
	c := &args.c.base
	for col := range cols {
		x0 := src[col]
		x1 := src[stride+col]
		x2 := src[2*stride+col]
		x3 := src[3*stride+col]
		e0 := x0 + x3
		e1 := x1 + x2
		o0 := x0 - x3
		o1 := x1 - x2
		if unscaled {
			dst[col] = e0 + e1
			dst[stride+col] = o0*c[1] + o1*c[2]
			dst[2*stride+col] = (e0 - e1) * c[0]
			dst[3*stride+col] = o0*c[2] - o1*c[1]
		} else {
			dst[col] = (e0 + e1) * 0.25
			t1 := o0*c[3] + o1*c[4]
			dst[stride+col] = t1 + t1
			dst[2*stride+col] = (e0 - e1) * 0.25
			t3 := o0*c[4] - o1*c[3]
			dst[3*stride+col] = t3 + t3
		}
	}
}

// fdctLeeSplitF64Go 纯Go参考实现，执行双精度大尺寸正向DCT的Lee偶奇行分解
// 入参: args 源矩阵、偶奇目标矩阵、余弦缩放表、半行数、列数与未归一化标志参数结构体
func fdctLeeSplitF64Go(args *fdctLeeSplitF64Args) {
	half := int(args.half)
	cols := int(args.cols)
	if half <= 0 || cols <= 0 {
		return
	}
	src := unsafe.Slice(args.src, 2*half*cols)
	ev := unsafe.Slice(args.ev, half*cols)
	od := unsafe.Slice(args.od, half*cols)
	sec := unsafe.Slice(args.sec, half)
	unscaled := args.unscaled != 0
	for r := range half {
		sTop := src[r*cols : (r+1)*cols]
		sBot := src[(2*half-1-r)*cols : (2*half-r)*cols]
		eRow := ev[r*cols : (r+1)*cols]
		oRow := od[r*cols : (r+1)*cols]
		s := sec[r]
		if unscaled {
			for c := range cols {
				a, b := sTop[c], sBot[c]
				eRow[c] = a + b
				oRow[c] = (a - b) * s
			}
		} else {
			for c := range cols {
				a, b := sTop[c], sBot[c]
				eRow[c] = (a + b) * 0.5
				oRow[c] = (a - b) * s
			}
		}
	}
}

// fdctLeeMergeF64Go 纯Go参考实现，执行双精度大尺寸正向DCT的Lee偶奇行合并
// 入参: args 偶奇输入矩阵、目标矩阵、半行数与列数参数结构体
func fdctLeeMergeF64Go(args *fdctLeeMergeF64Args) {
	half := int(args.half)
	cols := int(args.cols)
	if half <= 0 || cols <= 0 {
		return
	}
	ev := unsafe.Slice(args.ev, half*cols)
	od := unsafe.Slice(args.od, half*cols)
	dst := unsafe.Slice(args.dst, 2*half*cols)
	for r := range half - 1 {
		copy(dst[2*r*cols:(2*r+1)*cols], ev[r*cols:(r+1)*cols])
		oCur := od[r*cols : (r+1)*cols]
		oNext := od[(r+1)*cols : (r+2)*cols]
		dOdd := dst[(2*r+1)*cols : (2*r+2)*cols]
		for c := range cols {
			dOdd[c] = oCur[c] + oNext[c]
		}
	}
	copy(dst[(2*half-2)*cols:(2*half-1)*cols], ev[(half-1)*cols:half*cols])
	copy(dst[(2*half-1)*cols:2*half*cols], od[(half-1)*cols:half*cols])
}

// packFloat32ToRGB8Go 纯Go参考实现，将单精度三通道行精确量化打包为24位RGB或BGR字节行
// 入参: args 源三通道指针、目标字节指针与像素数参数结构体
func packFloat32ToRGB8Go(args *packFloat32RowArgs) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	rp := unsafe.Slice(args.r, n)
	gp := unsafe.Slice(args.g, n)
	bp := unsafe.Slice(args.b, n)
	dst := unsafe.Slice(args.dst, n*3)
	_ = rp[n-1]
	_ = gp[n-1]
	_ = bp[n-1]
	_ = dst[n*3-1]
	for x := range n {
		o := x * 3
		dst[o] = floatToUint8(rp[x])
		dst[o+1] = floatToUint8(gp[x])
		dst[o+2] = floatToUint8(bp[x])
	}
}

// transposeRectF32Go 纯Go参考实现，按4x4分块将rows*cols单精度矩阵转置写入cols*rows目标矩阵
// 入参: args 源指针、目标指针、源行数与源列数参数结构体
func transposeRectF32Go(args *transposeF32Args) {
	rows := int(args.rows)
	cols := int(args.cols)
	if rows <= 0 || cols <= 0 {
		return
	}
	n := rows * cols
	src := unsafe.Slice(args.src, n)
	dst := unsafe.Slice(args.dst, n)
	r4 := rows &^ 3
	c4 := cols &^ 3
	for r := 0; r < r4; r += 4 {
		s0 := src[r*cols:]
		s1 := src[(r+1)*cols:]
		s2 := src[(r+2)*cols:]
		s3 := src[(r+3)*cols:]
		for c := 0; c < c4; c += 4 {
			d0 := dst[c*rows+r:]
			d1 := dst[(c+1)*rows+r:]
			d2 := dst[(c+2)*rows+r:]
			d3 := dst[(c+3)*rows+r:]
			d0[0], d0[1], d0[2], d0[3] = s0[c], s1[c], s2[c], s3[c]
			d1[0], d1[1], d1[2], d1[3] = s0[c+1], s1[c+1], s2[c+1], s3[c+1]
			d2[0], d2[1], d2[2], d2[3] = s0[c+2], s1[c+2], s2[c+2], s3[c+2]
			d3[0], d3[1], d3[2], d3[3] = s0[c+3], s1[c+3], s2[c+3], s3[c+3]
		}
		for c := c4; c < cols; c++ {
			d := dst[c*rows+r:]
			d[0], d[1], d[2], d[3] = s0[c], s1[c], s2[c], s3[c]
		}
	}
	for r := r4; r < rows; r++ {
		s := src[r*cols:]
		for c := range cols {
			dst[c*rows+r] = s[c]
		}
	}
}

// transposeRectF32TailGo 补齐单精度矩形矩阵转置中非4倍数的尾行与尾列
// 入参: args 源指针、目标指针、源行数与源列数参数结构体
func transposeRectF32TailGo(args *transposeF32Args) {
	rows := int(args.rows)
	cols := int(args.cols)
	r4 := rows &^ 3
	c4 := cols &^ 3
	if r4 == rows && c4 == cols {
		return
	}
	n := rows * cols
	src := unsafe.Slice(args.src, n)
	dst := unsafe.Slice(args.dst, n)
	for r := range r4 {
		s := src[r*cols:]
		for c := c4; c < cols; c++ {
			dst[c*rows+r] = s[c]
		}
	}
	for r := r4; r < rows; r++ {
		s := src[r*cols:]
		for c := range cols {
			dst[c*rows+r] = s[c]
		}
	}
}

// buildFDCTConstF32 从双精度正向DCT常量表转换生成单精度常量表
// 入参: src 已初始化的双精度正向DCT常量结构体指针
// 返回: fdctConstF32 单精度正向DCT常量结构体
func buildFDCTConstF32(src *fdctConstF64) fdctConstF32 {
	var c fdctConstF32
	for i := range 13 {
		c.base[i] = float32(src.base[i])
	}
	for i := range 8 {
		c.sec16[i] = float32(src.sec16[i])
		c.s2Sec16Div16[i] = float32(src.s2Sec16Div16[i])
	}
	for i := range 16 {
		c.sec32[i] = float32(src.sec32[i])
		c.s2Sec32Div32[i] = float32(src.s2Sec32Div32[i])
	}
	c.eighth = 0.125
	c.half = 0.5
	return c
}

// buildFDCTLeeLargeConstF32 预计算64至256点单精度正向Lee分解所需的余弦缩放查找表
// 返回: fdctLeeLargeConstF32 64至256点单精度正向Lee常量结构体
func buildFDCTLeeLargeConstF32() fdctLeeLargeConstF32 {
	var c fdctLeeLargeConstF32
	sqrt2 := math.Sqrt2
	for i := range 32 {
		sec := 0.5 / math.Cos((2*float64(i)+1)*math.Pi/128.0)
		c.sec64[i] = float32(sec)
		c.s2Sec64Div64[i] = float32(sqrt2 * sec / 64.0)
	}
	for i := range 64 {
		sec := 0.5 / math.Cos((2*float64(i)+1)*math.Pi/256.0)
		c.sec128[i] = float32(sec)
		c.s2Sec128Div128[i] = float32(sqrt2 * sec / 128.0)
	}
	for i := range 128 {
		sec := 0.5 / math.Cos((2*float64(i)+1)*math.Pi/512.0)
		c.sec256[i] = float32(sec)
		c.s2Sec256Div256[i] = float32(sqrt2 * sec / 256.0)
	}
	return c
}

// fdct1D8F32Step 对8点单精度向量执行一维正向DCT（归一化或未归一化）
// 入参: x0至x7 8个单精度输入值, c 单精度正向DCT常量指针, unscaled 为真时执行未归一化版本
// 返回: 8个单精度变换系数
func fdct1D8F32Step(x0, x1, x2, x3, x4, x5, x6, x7 float32, c *fdctConstF32, unscaled bool) (float32, float32, float32, float32, float32, float32, float32, float32) {
	b := &c.base
	e0, o0 := x0+x7, x0-x7
	e1, o1 := x1+x6, x1-x6
	e2, o2 := x2+x5, x2-x5
	e3, o3 := x3+x4, x3-x4
	ee0, eo0 := e0+e3, e0-e3
	ee1, eo1 := e1+e2, e1-e2
	var y0, y2, y4, y6 float32
	if unscaled {
		y0 = ee0 + ee1
		y4 = (ee0 - ee1) * b[0]
		y2 = eo0*b[1] + eo1*b[2]
		y6 = eo0*b[2] - eo1*b[1]
		o0 *= b[5]
		o1 *= b[6]
		o2 *= b[7]
		o3 *= b[8]
	} else {
		y0 = (ee0 + ee1) * c.eighth
		y4 = (ee0 - ee1) * c.eighth
		y2 = eo0*b[3] + eo1*b[4]
		y6 = eo0*b[4] - eo1*b[3]
		o0 *= b[9]
		o1 *= b[10]
		o2 *= b[11]
		o3 *= b[12]
	}
	oe0, oo0 := o0+o3, o0-o3
	oe1, oo1 := o1+o2, o1-o2
	r0 := oe0 + oe1
	r2 := (oe0 - oe1) * b[0]
	r1 := oo0*b[1] + oo1*b[2]
	r3 := oo0*b[2] - oo1*b[1]
	y7 := r3
	y5 := r2 + r3
	y3 := r1 + r2
	y1 := r0 + r1
	return y0, y1, y2, y3, y4, y5, y6, y7
}

// fdct2D8x8F32StridedGo 纯Go参考实现，按源步长直接读取单精度8x8图像块并执行二维正向DCT
// 入参: args 源块首元素指针、目标64系数指针、常量表与源行字节步长参数结构体
func fdct2D8x8F32StridedGo(args *fdctColF32Args) {
	stride := int(args.strideBytes >> 2)
	if stride < 8 {
		stride = 8
	}
	src := unsafe.Slice(args.src, 7*stride+8)
	dst := unsafe.Slice(args.dst, 64)
	c := args.c
	var tmp [64]float32
	for col := range 8 {
		y0, y1, y2, y3, y4, y5, y6, y7 := fdct1D8F32Step(
			src[col], src[stride+col], src[2*stride+col], src[3*stride+col],
			src[4*stride+col], src[5*stride+col], src[6*stride+col], src[7*stride+col], c, false)
		tmp[col*8] = y0
		tmp[col*8+1] = y1
		tmp[col*8+2] = y2
		tmp[col*8+3] = y3
		tmp[col*8+4] = y4
		tmp[col*8+5] = y5
		tmp[col*8+6] = y6
		tmp[col*8+7] = y7
	}
	for col := range 8 {
		y0, y1, y2, y3, y4, y5, y6, y7 := fdct1D8F32Step(
			tmp[col], tmp[8+col], tmp[16+col], tmp[24+col],
			tmp[32+col], tmp[40+col], tmp[48+col], tmp[56+col], c, false)
		dst[col] = y0
		dst[8+col] = y1
		dst[16+col] = y2
		dst[24+col] = y3
		dst[32+col] = y4
		dst[40+col] = y5
		dst[48+col] = y6
		dst[56+col] = y7
	}
}

// fdctCol4F32Go 纯Go参考实现，对单精度矩阵执行4行逐列正向DCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func fdctCol4F32Go(args *fdctColF32Args) {
	stride := int(args.strideBytes >> 2)
	cols := int(args.cols)
	if cols <= 0 {
		return
	}
	unscaled := args.unscaled != 0
	src := unsafe.Slice(args.src, 4*stride)
	dst := unsafe.Slice(args.dst, 4*stride)
	b := &args.c.base
	for col := range cols {
		x0 := src[col]
		x1 := src[stride+col]
		x2 := src[2*stride+col]
		x3 := src[3*stride+col]
		e0, o0 := x0+x3, x0-x3
		e1, o1 := x1+x2, x1-x2
		if unscaled {
			dst[col] = e0 + e1
			dst[stride+col] = o0*b[1] + o1*b[2]
			dst[2*stride+col] = (e0 - e1) * b[0]
			dst[3*stride+col] = o0*b[2] - o1*b[1]
		} else {
			dst[col] = (e0 + e1) * 0.25
			t1 := o0*b[3] + o1*b[4]
			dst[stride+col] = t1 + t1
			dst[2*stride+col] = (e0 - e1) * 0.25
			t3 := o0*b[4] - o1*b[3]
			dst[3*stride+col] = t3 + t3
		}
	}
}

// fdctCol8F32Go 纯Go参考实现，对单精度矩阵执行8行逐列正向DCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func fdctCol8F32Go(args *fdctColF32Args) {
	stride := int(args.strideBytes >> 2)
	cols := int(args.cols)
	if cols <= 0 {
		return
	}
	unscaled := args.unscaled != 0
	src := unsafe.Slice(args.src, 8*stride)
	dst := unsafe.Slice(args.dst, 8*stride)
	c := args.c
	for col := range cols {
		y0, y1, y2, y3, y4, y5, y6, y7 := fdct1D8F32Step(
			src[col], src[stride+col], src[2*stride+col], src[3*stride+col],
			src[4*stride+col], src[5*stride+col], src[6*stride+col], src[7*stride+col], c, unscaled)
		dst[col] = y0
		dst[stride+col] = y1
		dst[2*stride+col] = y2
		dst[3*stride+col] = y3
		dst[4*stride+col] = y4
		dst[5*stride+col] = y5
		dst[6*stride+col] = y6
		dst[7*stride+col] = y7
	}
}

// fdctCol16F32Go 纯Go参考实现，对单精度矩阵执行16行逐列正向DCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func fdctCol16F32Go(args *fdctColF32Args) {
	stride := int(args.strideBytes >> 2)
	cols := int(args.cols)
	if cols <= 0 {
		return
	}
	unscaled := args.unscaled != 0
	src := unsafe.Slice(args.src, 16*stride)
	dst := unsafe.Slice(args.dst, 16*stride)
	c := args.c
	sec := &c.s2Sec16Div16
	if unscaled {
		sec = &c.sec16
	}
	var ev, od [8]float32
	for col := range cols {
		for r := range 8 {
			a := src[r*stride+col]
			b := src[(15-r)*stride+col]
			if unscaled {
				ev[r] = a + b
			} else {
				ev[r] = (a + b) * 0.5
			}
			od[r] = (a - b) * sec[r]
		}
		e0, e1, e2, e3, e4, e5, e6, e7 := fdct1D8F32Step(ev[0], ev[1], ev[2], ev[3], ev[4], ev[5], ev[6], ev[7], c, unscaled)
		o0, o1, o2, o3, o4, o5, o6, o7 := fdct1D8F32Step(od[0], od[1], od[2], od[3], od[4], od[5], od[6], od[7], c, true)
		dst[0*stride+col] = e0
		dst[1*stride+col] = o0 + o1
		dst[2*stride+col] = e1
		dst[3*stride+col] = o1 + o2
		dst[4*stride+col] = e2
		dst[5*stride+col] = o2 + o3
		dst[6*stride+col] = e3
		dst[7*stride+col] = o3 + o4
		dst[8*stride+col] = e4
		dst[9*stride+col] = o4 + o5
		dst[10*stride+col] = e5
		dst[11*stride+col] = o5 + o6
		dst[12*stride+col] = e6
		dst[13*stride+col] = o6 + o7
		dst[14*stride+col] = e7
		dst[15*stride+col] = o7
	}
}

// fdctCol32F32Go 纯Go参考实现，对单精度矩阵执行32行逐列正向DCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func fdctCol32F32Go(args *fdctColF32Args) {
	stride := int(args.strideBytes >> 2)
	cols := int(args.cols)
	if cols <= 0 {
		return
	}
	unscaled := args.unscaled != 0
	src := unsafe.Slice(args.src, 32*stride)
	dst := unsafe.Slice(args.dst, 32*stride)
	c := args.c
	sec32 := &c.s2Sec32Div32
	if unscaled {
		sec32 = &c.sec32
	}
	sec16Ev := &c.s2Sec16Div16
	if unscaled {
		sec16Ev = &c.sec16
	}
	var ev16, od16 [16]float32
	var e8, o8, oo [8]float32
	var odOut [16]float32
	for col := range cols {
		for r := range 16 {
			a := src[r*stride+col]
			b := src[(31-r)*stride+col]
			if unscaled {
				ev16[r] = a + b
			} else {
				ev16[r] = (a + b) * 0.5
			}
			od16[r] = (a - b) * sec32[r]
		}
		for r := range 8 {
			a, b := ev16[r], ev16[15-r]
			if unscaled {
				e8[r] = a + b
			} else {
				e8[r] = (a + b) * 0.5
			}
			o8[r] = (a - b) * sec16Ev[r]
		}
		ee0, ee1, ee2, ee3, ee4, ee5, ee6, ee7 := fdct1D8F32Step(e8[0], e8[1], e8[2], e8[3], e8[4], e8[5], e8[6], e8[7], c, unscaled)
		eo0, eo1, eo2, eo3, eo4, eo5, eo6, eo7 := fdct1D8F32Step(o8[0], o8[1], o8[2], o8[3], o8[4], o8[5], o8[6], o8[7], c, true)
		dst[0*stride+col] = ee0
		dst[2*stride+col] = eo0 + eo1
		dst[4*stride+col] = ee1
		dst[6*stride+col] = eo1 + eo2
		dst[8*stride+col] = ee2
		dst[10*stride+col] = eo2 + eo3
		dst[12*stride+col] = ee3
		dst[14*stride+col] = eo3 + eo4
		dst[16*stride+col] = ee4
		dst[18*stride+col] = eo4 + eo5
		dst[20*stride+col] = ee5
		dst[22*stride+col] = eo5 + eo6
		dst[24*stride+col] = ee6
		dst[26*stride+col] = eo6 + eo7
		dst[28*stride+col] = ee7
		dst[30*stride+col] = eo7
		for r := range 8 {
			a, b := od16[r], od16[15-r]
			e8[r] = a + b
			oo[r] = (a - b) * c.sec16[r]
		}
		oe0, oe1, oe2, oe3, oe4, oe5, oe6, oe7 := fdct1D8F32Step(e8[0], e8[1], e8[2], e8[3], e8[4], e8[5], e8[6], e8[7], c, true)
		oo0, oo1, oo2, oo3, oo4, oo5, oo6, oo7 := fdct1D8F32Step(oo[0], oo[1], oo[2], oo[3], oo[4], oo[5], oo[6], oo[7], c, true)
		odOut[0] = oe0
		odOut[1] = oo0 + oo1
		odOut[2] = oe1
		odOut[3] = oo1 + oo2
		odOut[4] = oe2
		odOut[5] = oo2 + oo3
		odOut[6] = oe3
		odOut[7] = oo3 + oo4
		odOut[8] = oe4
		odOut[9] = oo4 + oo5
		odOut[10] = oe5
		odOut[11] = oo5 + oo6
		odOut[12] = oe6
		odOut[13] = oo6 + oo7
		odOut[14] = oe7
		odOut[15] = oo7
		for r := range 15 {
			dst[(2*r+1)*stride+col] = odOut[r] + odOut[r+1]
		}
		dst[31*stride+col] = odOut[15]
	}
}

// quantizeACBlockF32Go 纯Go参考实现，对单精度系数块执行可选CfL减法与死区快速量化（>=1.5写入MinInt32哨兵）
// 入参: args 输入输出切片指针、元素数、步长倒数、CfL系数与死区分界阈值参数结构体
// 返回: int64 位0表示存在快速区非零系数，位1表示存在需慢路径精算的大系数哨兵
func quantizeACBlockF32Go(args *quantACBlockF32Args) int64 {
	n := int(args.n)
	if n <= 0 {
		return 0
	}
	raw := unsafe.Slice(args.raw, n)
	invDQ := unsafe.Slice(args.invDQ, n)
	qOut := unsafe.Slice(args.qOut, n)
	var recY, resOut []float32
	if args.recY != nil {
		recY = unsafe.Slice(args.recY, n)
		if args.resOut != nil {
			resOut = unsafe.Slice(args.resOut, n)
		}
	}
	invMul := args.invMul
	kCfL := args.kCfL
	t01 := args.t01
	t12 := args.t12
	dz := args.deadZone
	var flags int64
	for i := range n {
		v := raw[i]
		if recY != nil {
			v -= kCfL * recY[i]
			if resOut != nil {
				resOut[i] = v
			}
		}
		norm := v * (invMul * invDQ[i])
		absN := norm
		if absN < 0 {
			absN = -absN
		}
		if !(absN >= dz) || absN <= t01 {
			qOut[i] = 0
			continue
		}
		if absN >= 1.5 {
			qOut[i] = math.MinInt32
			flags |= 2
			continue
		}
		var q int32 = 1
		if absN > t12 {
			q = 2
		}
		if norm < 0 {
			q = -q
		}
		qOut[i] = q
		flags |= 1
	}
	return flags
}
