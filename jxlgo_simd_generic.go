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

//go:build (!amd64 && !arm64) || purego

package jxlgo

// gaborishRowSIMD 回退至纯Go标量Gaborish单行卷积实现
// 入参: args 行指针、长度与卷积权重参数结构体
func gaborishRowSIMD(args *gaborishRowArgs) {
	gaborishRowGo(args)
}

// epfSADHorizVert3ChSIMD 回退至纯Go标量三通道水平垂直加权SAD实现
// 入参: args 源行指针、目标H/V行指针与通道权重参数结构体
func epfSADHorizVert3ChSIMD(args *epfSADHVArgs) {
	epfSADHorizVert3ChGo(args)
}

// epfStep1Row3ChSIMD 回退至纯Go标量EPF Step1三通道单行滤波实现
// 入参: args 源行指针、H/V行指针、逆强度表与输出行指针参数结构体
func epfStep1Row3ChSIMD(args *epfStep1Row3ChArgs) {
	epfStep1Row3ChGo(args)
}

// epfStep2Row3ChSIMD 回退至纯Go标量EPF Step2三通道单行滤波实现
// 入参: args 源行指针、逆强度表、通道权重与输出行指针参数结构体
func epfStep2Row3ChSIMD(args *epfStep2Row3ChArgs) {
	epfStep2Row3ChGo(args)
}

// epfStep0Row3ChSIMD 回退至纯Go标量EPF Step0三通道单行滤波实现
// 入参: args 7行源指针表、逆强度表、通道权重与输出行指针参数结构体
func epfStep0Row3ChSIMD(args *epfStep0Row3ChArgs) {
	epfStep0Row3ChGo(args)
}

// idct2D8x8F32SIMD 回退至纯Go标量单精度8x8二维IDCT实现
// 入参: args 输入输出与常量表参数结构体
func idct2D8x8F32SIMD(args *idctColF32Args) {
	idct2D8x8F32Go(args)
}

// idctCol16F32SIMD 回退至纯Go标量单精度16行逐列IDCT实现
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func idctCol16F32SIMD(args *idctColF32Args) {
	idctCol16F32Go(args)
}

// idctCol32F32SIMD 回退至纯Go标量单精度32行逐列IDCT实现
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func idctCol32F32SIMD(args *idctColF32Args) {
	idctCol32F32Go(args)
}

// idct2D8x8F64SIMD 回退至纯Go标量双精度8x8二维IDCT实现
// 入参: args 输入输出与常量表参数结构体
func idct2D8x8F64SIMD(args *idctColF64Args) {
	idct2D8x8F64Go(args)
}

// idctCol16F64SIMD 回退至纯Go标量双精度16行逐列IDCT实现
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func idctCol16F64SIMD(args *idctColF64Args) {
	idctCol16F64Go(args)
}

// idctCol32F64SIMD 回退至纯Go标量双精度32行逐列IDCT实现
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func idctCol32F64SIMD(args *idctColF64Args) {
	idctCol32F64Go(args)
}

// xybToLinearSRGBSIMD 回退至纯Go标量XYB至线性sRGB转换实现
// 入参: args 三通道切片指针、长度、偏置与已缩放Opsin逆矩阵参数结构体
func xybToLinearSRGBSIMD(args *xybRowArgs) {
	xybToLinearSRGBGo(args)
}

// ycbcrToRGBSIMD 回退至纯Go标量YCbCr至RGB转换实现
// 入参: args 三通道切片指针与长度参数结构体
func ycbcrToRGBSIMD(args *ycbcrRowArgs) {
	ycbcrToRGBGo(args)
}

// srgbOETFSliceSIMD 回退至纯Go标量sRGB光电传递函数切片转换实现
// 入参: args 单精度切片指针与长度参数结构体
func srgbOETFSliceSIMD(args *srgbSliceArgs) {
	srgbOETFSliceGo(args)
}

// srgbEOTFSliceSIMD 回退至纯Go标量sRGB电光传递函数切片转换实现
// 入参: args 单精度切片指针与长度参数结构体
func srgbEOTFSliceSIMD(args *srgbSliceArgs) {
	srgbEOTFSliceGo(args)
}

// idctCol4F32SIMD 回退至纯Go标量单精度4行逐列IDCT实现
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func idctCol4F32SIMD(args *idctColF32Args) {
	idctCol4F32Go(args)
}

// idctCol8F32SIMD 回退至纯Go标量单精度8行逐列IDCT实现
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func idctCol8F32SIMD(args *idctColF32Args) {
	idctCol8F32Go(args)
}

// packFloat32ToNRGBA8SIMD 回退至纯Go标量单精度RGB(A)到NRGBA8行打包实现
// 入参: args 源通道指针、目标字节指针与像素数参数结构体
func packFloat32ToNRGBA8SIMD(args *packFloat32RowArgs) {
	packFloat32ToNRGBA8Go(args)
}

// packFloat32ToRGBA8SIMD 回退至纯Go标量单精度预乘RGBA到RGBA8行打包实现
// 入参: args 源通道指针、目标字节指针与像素数参数结构体
func packFloat32ToRGBA8SIMD(args *packFloat32RowArgs) {
	packFloat32ToRGBA8Go(args)
}

// packFloat32ToGray8SIMD 回退至纯Go标量单精度灰度到Gray8行打包实现
// 入参: args 源通道指针、目标字节指针与像素数参数结构体
func packFloat32ToGray8SIMD(args *packFloat32RowArgs) {
	packFloat32ToGray8Go(args)
}

// packFloat32ToNRGBA64SIMD 回退至纯Go标量单精度RGB(A)到大端NRGBA64或RGBA64行打包实现
// 入参: args 源通道指针、目标字节指针、像素数与预乘标志参数结构体
func packFloat32ToNRGBA64SIMD(args *packFloat32RowArgs) {
	packFloat32ToNRGBA64Go(args)
}

// scaleXYBPlanesSIMD 回退至纯Go标量XYB到ScaledXYB缩放实现
// 入参: args 三通道切片指针与长度参数结构体
func scaleXYBPlanesSIMD(args *scaleXYBArgs) {
	scaleXYBPlanesGo(args)
}

// unscaleXYBPlanesSIMD 回退至纯Go标量ScaledXYB到XYB反缩放实现
// 入参: args 三通道切片指针与长度参数结构体
func unscaleXYBPlanesSIMD(args *scaleXYBArgs) {
	unscaleXYBPlanesGo(args)
}

// upsampleH2xRowSIMD 回退至纯Go标量单行中段水平2倍上采样实现
// 入参: args 源中段指针、目标指针与源像素数参数结构体
func upsampleH2xRowSIMD(args *upsampleH2xRowArgs) {
	upsampleH2xRowGo(args)
}

// upsampleV2xRowSIMD 回退至纯Go标量垂直2倍双行上采样实现
// 入参: args 上中下三源行指针、目标双行指针与宽度参数结构体
func upsampleV2xRowSIMD(args *upsampleV2xRowArgs) {
	upsampleV2xRowGo(args)
}

// inverseRCTSIMD 回退至纯Go标量Modular可逆颜色逆变换实现
// 入参: args 输入三通道、输出三通道、像素数与变换类型参数结构体
func inverseRCTSIMD(args *inverseRCTArgs) {
	inverseRCTGo(args)
}

// vertISqueezeRowSIMD 回退至纯Go标量垂直逆Squeeze单行重建实现
// 入参: args 均值行、残差行、下均值行、上重建行、双目标行指针与宽度参数结构体
func vertISqueezeRowSIMD(args *vertISqueezeRowArgs) {
	vertISqueezeRowGo(args)
}

// packInt32ToNRGBA8SIMD 回退至纯Go实现执行int32 RGB(A)到8位NRGBA或预乘RGBA行打包
// 入参: args 源整数通道指针、目标字节指针、像素数与预乘标志参数结构体
func packInt32ToNRGBA8SIMD(args *packInt32RowArgs) {
	packInt32ToNRGBA8Go(args)
}

// horizISqueeze8RowsSIMD 回退至纯Go无边界检查路径执行水平逆Squeeze行重建
// 入参: args 连续8行的均值指针、残差指针、目标指针与宽度参数结构体
// 返回: int 始终返回0
func horizISqueeze8RowsSIMD(args *horizISqueezeRowsArgs) int {
	return 0
}

// invGaborishRowSIMD 回退至纯Go标量逆Gaborish 5x5单行卷积实现
// 入参: args 5行源指针、目标指针、长度与对称核系数参数结构体
func invGaborishRowSIMD(args *invGaborishRowArgs) {
	invGaborishRowGo(args)
}

// fdct2D8x8F64SIMD 回退至纯Go标量双精度8x8二维正向DCT实现
// 入参: args 输入输出与常量表参数结构体
func fdct2D8x8F64SIMD(args *fdctColF64Args) {
	fdct2D8x8F64Go(args)
}

// fdctCol8F64SIMD 回退至纯Go标量双精度8行逐列正向DCT实现
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func fdctCol8F64SIMD(args *fdctColF64Args) {
	fdctCol8F64Go(args)
}

// fdctCol16F64SIMD 回退至纯Go标量双精度16行逐列正向DCT实现
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func fdctCol16F64SIMD(args *fdctColF64Args) {
	fdctCol16F64Go(args)
}

// fdctCol32F64SIMD 回退至纯Go标量双精度32行逐列正向DCT实现
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func fdctCol32F64SIMD(args *fdctColF64Args) {
	fdctCol32F64Go(args)
}

// linearSRGBToXYBSIMD 回退至纯Go标量线性sRGB至XYB转换实现
// 入参: args 输入输出平面指针、长度、缩放矩阵与偏置参数结构体
func linearSRGBToXYBSIMD(args *linearSRGBToXYBArgs) {
	linearSRGBToXYBGo(args)
}

// rgbToYCbCrSIMD 回退至纯Go标量RGB至JXL YCbCr转换实现
// 入参: args 输入RGB指针、输出Cb/Y/Cr指针与长度参数结构体
func rgbToYCbCrSIMD(args *rgbToYCbCrArgs) {
	rgbToYCbCrGo(args)
}

// vertFSqueezeAvgRowSIMD 回退至纯Go标量垂直正向Squeeze单行均值实现
// 入参: args 两源行指针、目标均值行指针与宽度参数结构体
func vertFSqueezeAvgRowSIMD(args *vertFSqueezeAvgRowArgs) {
	vertFSqueezeAvgRowGo(args)
}

// vertFSqueezeResRowSIMD 回退至纯Go标量垂直正向Squeeze单行残差实现
// 入参: args 两源行、当前均值、下一均值、上方源行与目标残差行指针参数结构体
func vertFSqueezeResRowSIMD(args *vertFSqueezeResRowArgs) {
	vertFSqueezeResRowGo(args)
}

// horizFSqueezeAvgRowSIMD 回退至纯Go标量水平正向Squeeze单行均值实现
// 入参: args 源行指针、目标均值行指针与残差宽度参数结构体
func horizFSqueezeAvgRowSIMD(args *horizFSqueezeAvgRowArgs) {
	horizFSqueezeAvgRowGo(args)
}

// horizFSqueezeResRowSIMD 回退至纯Go标量水平正向Squeeze内区单行残差实现
// 入参: args 源行内区指针、均值行内区指针、目标残差指针与元素数参数结构体
func horizFSqueezeResRowSIMD(args *horizFSqueezeResRowArgs) {
	horizFSqueezeResRowGo(args)
}

// idctLeeSplitF32SIMD 回退至纯Go标量单精度Lee偶奇行分解实现
// 入参: args 源矩阵指针、偶奇目标指针、半行数与列数参数结构体
func idctLeeSplitF32SIMD(args *idctLeeSplitF32Args) {
	idctLeeSplitF32Go(args)
}

// idctLeeMergeF32SIMD 回退至纯Go标量单精度Lee蝶形合并实现
// 入参: args 偶奇输入指针、目标矩阵指针、余弦倒数表、半行数与列数参数结构体
func idctLeeMergeF32SIMD(args *idctLeeMergeF32Args) {
	idctLeeMergeF32Go(args)
}

// upsample5x5RowSIMD 回退至纯Go标量5x5非可分离上采样内区单源行卷积实现
// 入参: args 5源行内区指针、目标指针、展平核表、目标字节跨度、源像素数、上采样倍率与输出行数参数结构体
func upsample5x5RowSIMD(args *upsample5x5RowArgs) {
	upsample5x5RowGo(args)
}

// applyMat3RowSIMD 回退至纯Go标量三通道3x3双精度矩阵乘实现
// 入参: args 三通道切片指针、像素数与3x3双精度矩阵参数结构体
func applyMat3RowSIMD(args *mat3RowArgs) {
	applyMat3RowGo(args)
}

// mergeLinearGrayRowSIMD 回退至纯Go标量线性RGB至灰度双精度合并实现
// 入参: args 三通道切片指针与像素数参数结构体
func mergeLinearGrayRowSIMD(args *mergeLinearGrayArgs) {
	mergeLinearGrayRowGo(args)
}

// epfSADHorizVert1ChSIMD 回退至纯Go标量单通道水平垂直加权SAD实现
// 入参: args 源行指针、目标H/V行指针、长度与单通道总权重参数结构体
func epfSADHorizVert1ChSIMD(args *epfSADHV1ChArgs) {
	epfSADHorizVert1ChGo(args)
}

// epfStep0Row1ChSIMD 回退至纯Go标量EPF Step0单通道单行滤波实现
// 入参: args 7行源指针表、逆强度表、输出行指针、邻域偏移表与像素数参数结构体
func epfStep0Row1ChSIMD(args *epfStep0Row1ChArgs) {
	epfStep0Row1ChGo(args)
}

// epfStep1Row1ChSIMD 回退至纯Go标量EPF Step1单通道单行滤波实现
// 入参: args 源行指针、H/V行指针、逆强度表、输出行指针与像素数参数结构体
func epfStep1Row1ChSIMD(args *epfStep1Row1ChArgs) {
	epfStep1Row1ChGo(args)
}

// epfStep2Row1ChSIMD 回退至纯Go标量EPF Step2单通道单行滤波实现
// 入参: args 源行指针、逆强度表、输出行指针与像素数参数结构体
func epfStep2Row1ChSIMD(args *epfStep2Row1ChArgs) {
	epfStep2Row1ChGo(args)
}

// mat3F64InPlaceSIMD 回退至纯Go标量双精度三通道原地3x3矩阵乘实现
// 入参: args 双精度三通道指针、像素数与3x3双精度矩阵参数结构体
func mat3F64InPlaceSIMD(args *mat3F64Args) {
	mat3F64InPlaceGo(args)
}

// mat3F32ToF64SIMD 回退至纯Go标量单精度至双精度三通道3x3矩阵乘实现
// 入参: args 单精度源通道、双精度目标通道、像素数与3x3双精度矩阵参数结构体
func mat3F32ToF64SIMD(args *mat3F32ToF64Args) {
	mat3F32ToF64Go(args)
}

// mat3F64ToF32SIMD 回退至纯Go标量双精度至单精度三通道3x3矩阵乘实现
// 入参: args 双精度源通道、单精度目标通道、像素数与3x3双精度矩阵参数结构体
func mat3F64ToF32SIMD(args *mat3F64ToF32Args) {
	mat3F64ToF32Go(args)
}

// clut3DTetraF64SIMD 回退至纯Go标量三维ICC查找表批量四面体插值实现
// 入参: args 输入输出通道指针、CLUT表指针、网格尺寸与步长参数结构体
func clut3DTetraF64SIMD(args *clut3DF64Args) {
	clut3DTetraF64Go(args)
}

// clut4DF64SIMD 回退至纯Go标量四维ICC查找表批量四线性张量积插值实现
// 入参: args 四输入三或四输出通道指针、CLUT表指针、网格尺寸与步长参数结构体
func clut4DF64SIMD(args *clut4DF64Args) {
	clut4DF64Go(args)
}

// xybToSRGBFusedSIMD 回退至纯Go标量单趟XYB至sRGB转换实现
// 入参: args 三通道切片指针、长度、偏置与已缩放Opsin逆矩阵参数结构体
func xybToSRGBFusedSIMD(args *xybRowArgs) {
	xybToSRGBFusedGo(args)
}

// packFloat32ToRGB8SIMD 回退至纯Go标量单精度三通道到24位RGB或BGR行打包实现
// 入参: args 源三通道指针、目标字节指针与像素数参数结构体
func packFloat32ToRGB8SIMD(args *packFloat32RowArgs) {
	packFloat32ToRGB8Go(args)
}

// fdctCol4F64SIMD 回退至纯Go标量双精度4行逐列正向DCT实现
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func fdctCol4F64SIMD(args *fdctColF64Args) {
	fdctCol4F64Go(args)
}

// fdctLeeSplitF64SIMD 回退至纯Go标量双精度Lee偶奇行分解实现
// 入参: args 源矩阵、偶奇目标矩阵、余弦缩放表、半行数、列数与未归一化标志参数结构体
func fdctLeeSplitF64SIMD(args *fdctLeeSplitF64Args) {
	fdctLeeSplitF64Go(args)
}

// fdctLeeMergeF64SIMD 回退至纯Go标量双精度Lee偶奇行合并实现
// 入参: args 偶奇输入矩阵、目标矩阵、半行数与列数参数结构体
func fdctLeeMergeF64SIMD(args *fdctLeeMergeF64Args) {
	fdctLeeMergeF64Go(args)
}

// transposeRectF32SIMD 回退至纯Go标量单精度矩形矩阵分块转置实现
// 入参: args 源指针、目标指针、源行数与源列数参数结构体
func transposeRectF32SIMD(args *transposeF32Args) {
	transposeRectF32Go(args)
}

// fdct2D8x8F32StridedSIMD 回退至纯Go标量带步长单精度8x8二维正向DCT实现
// 入参: args 源块指针、目标指针、常量表与源行字节步长参数结构体
func fdct2D8x8F32StridedSIMD(args *fdctColF32Args) {
	fdct2D8x8F32StridedGo(args)
}

// fdctCol4F32SIMD 回退至纯Go标量单精度4行逐列正向DCT实现
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func fdctCol4F32SIMD(args *fdctColF32Args) {
	fdctCol4F32Go(args)
}

// fdctCol8F32SIMD 回退至纯Go标量单精度8行逐列正向DCT实现
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func fdctCol8F32SIMD(args *fdctColF32Args) {
	fdctCol8F32Go(args)
}

// fdctCol16F32SIMD 回退至纯Go标量单精度16行逐列正向DCT实现
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func fdctCol16F32SIMD(args *fdctColF32Args) {
	fdctCol16F32Go(args)
}

// fdctCol32F32SIMD 回退至纯Go标量单精度32行逐列正向DCT实现
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func fdctCol32F32SIMD(args *fdctColF32Args) {
	fdctCol32F32Go(args)
}

// quantizeACBlockF32SIMD 回退至纯Go标量单精度交流系数死区量化实现
// 入参: args 输入输出切片指针、元素数、步长倒数、CfL系数与死区分界阈值参数结构体
// 返回: int64 位0表示存在快速区非零系数，位1表示存在需慢路径精算的大系数哨兵
func quantizeACBlockF32SIMD(args *quantACBlockF32Args) int64 {
	return quantizeACBlockF32Go(args)
}
