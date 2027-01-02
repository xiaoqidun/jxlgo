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

//go:build arm64 && !purego

package jxlgo

import "unsafe"

// gaborishRowNEON 使用ARM64 NEON指令集4像素并行计算单行3x3对称Gaborish卷积
// 入参: args 行指针、长度与归一化卷积权重参数结构体
//
//go:noescape
func gaborishRowNEON(args *gaborishRowArgs)

// epfSADHorizVert3ChNEON 使用ARM64 NEON指令集4像素并行计算三通道单行水平与垂直加权SAD
// 入参: args 源行指针、目标H/V行指针与通道权重参数结构体
//
//go:noescape
func epfSADHorizVert3ChNEON(args *epfSADHVArgs)

// epfStep1Row3ChNEON 使用ARM64 NEON指令集4像素并行执行EPF Step1三通道单行滤波
// 入参: args 源行指针、H/V行指针、逆强度表与输出行指针参数结构体
//
//go:noescape
func epfStep1Row3ChNEON(args *epfStep1Row3ChArgs)

// epfStep2Row3ChNEON 使用ARM64 NEON指令集4像素并行执行EPF Step2三通道单行滤波
// 入参: args 源行指针、逆强度表、通道权重与输出行指针参数结构体
//
//go:noescape
func epfStep2Row3ChNEON(args *epfStep2Row3ChArgs)

// epfStep0Row3ChNEON 使用ARM64 NEON指令集4像素并行执行EPF Step0三通道单行滤波
// 入参: args 7行源指针表、逆强度表、通道权重与输出行指针参数结构体
//
//go:noescape
func epfStep0Row3ChNEON(args *epfStep0Row3ChArgs)

// idct2D8x8F32NEON 使用ARM64 NEON指令集4列并行执行单精度8x8二维IDCT
// 入参: args 输入输出与常量表参数结构体
//
//go:noescape
func idct2D8x8F32NEON(args *idctColF32Args)

// idctCol16F32NEON 使用ARM64 NEON指令集4列并行执行单精度16行逐列IDCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
//
//go:noescape
func idctCol16F32NEON(args *idctColF32Args)

// idctCol32F32NEON 使用ARM64 NEON指令集4列并行执行单精度32行逐列IDCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
//
//go:noescape
func idctCol32F32NEON(args *idctColF32Args)

// idct2D8x8F64NEON 使用ARM64 NEON指令集2列并行执行双精度8x8二维IDCT
// 入参: args 输入输出与常量表参数结构体
//
//go:noescape
func idct2D8x8F64NEON(args *idctColF64Args)

// idctCol16F64NEON 使用ARM64 NEON指令集2列并行执行双精度16行逐列IDCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
//
//go:noescape
func idctCol16F64NEON(args *idctColF64Args)

// idctCol32F64NEON 使用ARM64 NEON指令集2列并行执行双精度32行逐列IDCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
//
//go:noescape
func idctCol32F64NEON(args *idctColF64Args)

// xybToLinearSRGBNEON 使用ARM64 NEON指令集4像素并行就地将XYB转换为线性sRGB
// 入参: args 三通道切片指针、长度、偏置与已缩放Opsin逆矩阵参数结构体
//
//go:noescape
func xybToLinearSRGBNEON(args *xybRowArgs)

// ycbcrToRGBNEON 使用ARM64 NEON指令集4像素并行就地将JXL YCbCr转换为RGB
// 入参: args 三通道切片指针与长度参数结构体
//
//go:noescape
func ycbcrToRGBNEON(args *ycbcrRowArgs)

// srgbOETFNEON 使用ARM64 NEON指令集4像素并行计算单精度sRGB光电传递函数，遇超大或非有限数时返回已完成索引
// 入参: args 单精度切片指针与长度参数结构体
// 返回: int64 向量主循环已完成处理的元素数量
//
//go:noescape
func srgbOETFNEON(args *srgbSliceArgs) int64

// srgbEOTFNEON 使用ARM64 NEON指令集4像素并行计算单精度sRGB电光传递函数，遇超大或非有限数时返回已完成索引
// 入参: args 单精度切片指针与长度参数结构体
// 返回: int64 向量主循环已完成处理的元素数量
//
//go:noescape
func srgbEOTFNEON(args *srgbSliceArgs) int64

// idctCol4F32NEON 使用ARM64 NEON指令集4列并行执行单精度4行逐列IDCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
//
//go:noescape
func idctCol4F32NEON(args *idctColF32Args)

// idctCol8F32NEON 使用ARM64 NEON指令集4列并行执行单精度8行逐列IDCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
//
//go:noescape
func idctCol8F32NEON(args *idctColF32Args)

// packFloat32ToNRGBA8NEON 使用ARM64 NEON指令集4像素并行双精度精确量化打包单精度RGB(A)为8位NRGBA或RGBA字节行
// 入参: args 源通道指针、目标字节指针、像素数与预乘标志参数结构体
// 返回: int64 向量主循环已完成处理的像素数
//
//go:noescape
func packFloat32ToNRGBA8NEON(args *packFloat32RowArgs) int64

// packFloat32ToGray8NEON 使用ARM64 NEON指令集4像素并行双精度精确量化打包单精度灰度行为8位Gray字节行
// 入参: args 源通道指针、目标字节指针与像素数参数结构体
// 返回: int64 向量主循环已完成处理的像素数
//
//go:noescape
func packFloat32ToGray8NEON(args *packFloat32RowArgs) int64

// packFloat32ToNRGBA64NEON 使用ARM64 NEON指令集4像素并行双精度精确量化打包单精度RGB(A)为大端16位NRGBA64或RGBA64字节行
// 入参: args 源通道指针、目标字节指针、像素数与预乘标志参数结构体
// 返回: int64 向量主循环已完成处理的像素数
//
//go:noescape
func packFloat32ToNRGBA64NEON(args *packFloat32RowArgs) int64

// scaleXYBPlanesNEON 使用ARM64 NEON指令集4像素并行双精度精确执行XYB到ScaledXYB就地缩放
// 入参: args 三通道切片指针与长度参数结构体
// 返回: int64 向量主循环已完成处理的像素数
//
//go:noescape
func scaleXYBPlanesNEON(args *scaleXYBArgs) int64

// unscaleXYBPlanesNEON 使用ARM64 NEON指令集4像素并行双精度精确执行ScaledXYB到XYB就地反缩放
// 入参: args 三通道切片指针与长度参数结构体
// 返回: int64 向量主循环已完成处理的像素数
//
//go:noescape
func unscaleXYBPlanesNEON(args *scaleXYBArgs) int64

// upsampleH2xRowNEON 使用ARM64 NEON指令集4源像素并行计算单行中段水平2倍上采样并交织写出8目标像素
// 入参: args 源中段指针、目标指针与源像素数参数结构体
// 返回: int64 向量主循环已完成处理的源像素数
//
//go:noescape
func upsampleH2xRowNEON(args *upsampleH2xRowArgs) int64

// upsampleV2xRowNEON 使用ARM64 NEON指令集4像素并行计算垂直2倍双行上采样
// 入参: args 上中下三源行指针、目标双行指针与宽度参数结构体
// 返回: int64 向量主循环已完成处理的像素数
//
//go:noescape
func upsampleV2xRowNEON(args *upsampleV2xRowArgs) int64

// inverseRCTNEON 使用ARM64 NEON指令集4像素并行执行无溢出Modular可逆颜色逆变换
// 入参: args 输入三通道、输出三通道、像素数与变换类型参数结构体
// 返回: int64 向量主循环已完成处理的像素数
//
//go:noescape
func inverseRCTNEON(args *inverseRCTArgs) int64

// vertISqueezeRowNEON 使用ARM64 NEON指令集4像素并行执行垂直逆Squeeze单行重建，遇超出27位安全范围样本提前返回
// 入参: args 均值行、残差行、下均值行、上重建行、双目标行指针与宽度参数结构体
// 返回: int64 向量主循环已完成处理的像素数
//
//go:noescape
func vertISqueezeRowNEON(args *vertISqueezeRowArgs) int64

// invGaborishRowNEON 使用ARM64 NEON指令集4像素并行计算单行5x5对称逆Gaborish卷积
// 入参: args 5行源指针、目标指针、长度与对称核系数参数结构体
//
//go:noescape
func invGaborishRowNEON(args *invGaborishRowArgs)

// fdct2D8x8F64NEON 使用ARM64 NEON指令集2列并行执行双精度8x8二维正向DCT
// 入参: args 输入输出与常量表参数结构体
//
//go:noescape
func fdct2D8x8F64NEON(args *fdctColF64Args)

// fdctCol8F64NEON 使用ARM64 NEON指令集2列并行执行双精度8行逐列正向DCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
//
//go:noescape
func fdctCol8F64NEON(args *fdctColF64Args)

// fdctCol16F64NEON 使用ARM64 NEON指令集2列并行执行双精度16行逐列正向DCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
//
//go:noescape
func fdctCol16F64NEON(args *fdctColF64Args)

// fdctCol32F64NEON 使用ARM64 NEON指令集2列并行执行双精度32行逐列正向DCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
//
//go:noescape
func fdctCol32F64NEON(args *fdctColF64Args)

// linearSRGBToXYBNEON 使用ARM64 NEON指令集2像素并行双精度精确执行线性sRGB至XYB转换，遇非零越界或非有限值提前返回已完成像素数
// 入参: args 输入输出平面指针、长度、缩放矩阵与偏置参数结构体
// 返回: int64 向量主循环已完成处理的像素数
//
//go:noescape
func linearSRGBToXYBNEON(args *linearSRGBToXYBArgs) int64

// rgbToYCbCrNEON 使用ARM64 NEON指令集2像素并行双精度精确执行RGB至JXL YCbCr转换
// 入参: args 输入RGB指针、输出Cb/Y/Cr指针与长度参数结构体
// 返回: int64 向量主循环已完成处理的像素数
//
//go:noescape
func rgbToYCbCrNEON(args *rgbToYCbCrArgs) int64

// vertFSqueezeAvgRowNEON 使用ARM64 NEON指令集4像素并行计算垂直正向Squeeze单行均值，遇超出27位安全范围样本提前返回
// 入参: args 两源行指针、目标均值行指针与宽度参数结构体
// 返回: int64 向量主循环已完成处理的像素数
//
//go:noescape
func vertFSqueezeAvgRowNEON(args *vertFSqueezeAvgRowArgs) int64

// vertFSqueezeResRowNEON 使用ARM64 NEON指令集4像素并行计算垂直正向Squeeze单行残差，遇超出27位安全范围样本提前返回
// 入参: args 两源行、当前均值、下一均值、上方源行与目标残差行指针参数结构体
// 返回: int64 向量主循环已完成处理的像素数
//
//go:noescape
func vertFSqueezeResRowNEON(args *vertFSqueezeResRowArgs) int64

// horizFSqueezeAvgRowNEON 使用ARM64 NEON指令集4对并行计算水平正向Squeeze单行均值，遇超出27位安全范围样本提前返回
// 入参: args 源行指针、目标均值行指针与残差宽度参数结构体
// 返回: int64 向量主循环已完成处理的均值像素数
//
//go:noescape
func horizFSqueezeAvgRowNEON(args *horizFSqueezeAvgRowArgs) int64

// horizFSqueezeResRowNEON 使用ARM64 NEON指令集4列并行计算水平正向Squeeze内区单行残差，遇超出27位安全范围样本提前返回
// 入参: args 源行内区指针、均值行内区指针、目标残差指针与元素数参数结构体
// 返回: int64 向量主循环已完成处理的残差列数
//
//go:noescape
func horizFSqueezeResRowNEON(args *horizFSqueezeResRowArgs) int64

// idctLeeSplitF32NEON 使用ARM64 NEON指令集4列并行执行单精度大尺寸IDCT的Lee偶奇行分解
// 入参: args 源矩阵指针、偶奇目标指针、半行数与列数参数结构体
//
//go:noescape
func idctLeeSplitF32NEON(args *idctLeeSplitF32Args)

// idctLeeMergeF32NEON 使用ARM64 NEON指令集4列并行执行单精度大尺寸IDCT的Lee蝶形合并
// 入参: args 偶奇输入指针、目标矩阵指针、余弦倒数表、半行数与列数参数结构体
//
//go:noescape
func idctLeeMergeF32NEON(args *idctLeeMergeF32Args)

// upsample5x5RowNEON 使用ARM64 NEON指令集4源像素并行执行5x5非可分离上采样内区单源行卷积与极值钳位
// 入参: args 5源行内区指针、目标指针、展平核表、目标字节跨度、源像素数、上采样倍率与输出行数参数结构体
// 返回: int64 向量主循环已完成处理的源像素数
//
//go:noescape
func upsample5x5RowNEON(args *upsample5x5RowArgs) int64

// applyMat3RowNEON 使用ARM64 NEON指令集2像素并行以双精度执行三通道3x3广色域矩阵乘
// 入参: args 三通道切片指针、像素数与3x3双精度矩阵参数结构体
// 返回: int64 向量主循环已完成处理的像素数
//
//go:noescape
func applyMat3RowNEON(args *mat3RowArgs) int64

// mergeLinearGrayRowNEON 使用ARM64 NEON指令集2像素并行以双精度执行线性RGB至灰度合并
// 入参: args 三通道切片指针与像素数参数结构体
// 返回: int64 向量主循环已完成处理的像素数
//
//go:noescape
func mergeLinearGrayRowNEON(args *mergeLinearGrayArgs) int64

// epfSADHorizVert1ChNEON 使用ARM64 NEON指令集计算EPF Step1单通道单行水平与垂直加权SAD
// 入参: args 源行指针、目标H/V行指针、长度与单通道总权重参数结构体
//
//go:noescape
func epfSADHorizVert1ChNEON(args *epfSADHV1ChArgs)

// epfStep0Row1ChNEON 使用ARM64 NEON指令集执行EPF Step0单通道单行12邻域滤波
// 入参: args 7行源指针表、逆强度表、输出行指针、邻域偏移表与像素数参数结构体
//
//go:noescape
func epfStep0Row1ChNEON(args *epfStep0Row1ChArgs)

// epfStep1Row1ChNEON 使用ARM64 NEON指令集基于预计算H/V执行EPF Step1单通道单行滤波
// 入参: args 源行指针、H/V行指针、逆强度表、输出行指针与像素数参数结构体
//
//go:noescape
func epfStep1Row1ChNEON(args *epfStep1Row1ChArgs)

// epfStep2Row1ChNEON 使用ARM64 NEON指令集执行EPF Step2单通道单行4邻域滤波
// 入参: args 源行指针、逆强度表、输出行指针与像素数参数结构体
//
//go:noescape
func epfStep2Row1ChNEON(args *epfStep2Row1ChArgs)

// packInt32ToNRGBA8NEON 使用ARM64 NEON指令集4像素并行将int32 RGB(A)钳制打包为8位NRGBA或预乘RGBA字节
// 入参: args 源整数通道指针、目标字节指针、像素数与预乘标志参数结构体
// 返回: int64 向量主循环已完成处理的像素数
//
//go:noescape
func packInt32ToNRGBA8NEON(args *packInt32RowArgs) int64

// horizISqueeze8RowsNEON 使用ARM64 NEON指令集按4列步进对8行并行执行水平逆Squeeze重建，遇超出27位安全范围样本提前返回
// 入参: args 连续8行的均值指针、残差指针、目标指针与宽度参数结构体
// 返回: int64 向量主循环已安全写回的残差列数
//
//go:noescape
func horizISqueeze8RowsNEON(args *horizISqueezeRowsArgs) int64

// mat3F64InPlaceNEON 使用ARM64 NEON指令集2像素并行就地执行双精度三通道3x3矩阵乘
// 入参: args 双精度三通道指针、像素数与3x3双精度矩阵参数结构体
// 返回: int64 向量主循环已完成处理的像素数
//
//go:noescape
func mat3F64InPlaceNEON(args *mat3F64Args) int64

// mat3F32ToF64NEON 使用ARM64 NEON指令集2像素并行执行单精度至双精度三通道3x3矩阵乘
// 入参: args 单精度源通道、双精度目标通道、像素数与3x3双精度矩阵参数结构体
// 返回: int64 向量主循环已完成处理的像素数
//
//go:noescape
func mat3F32ToF64NEON(args *mat3F32ToF64Args) int64

// mat3F64ToF32NEON 使用ARM64 NEON指令集2像素并行执行双精度至单精度三通道3x3矩阵乘
// 入参: args 双精度源通道、单精度目标通道、像素数与3x3双精度矩阵参数结构体
// 返回: int64 向量主循环已完成处理的像素数
//
//go:noescape
func mat3F64ToF32NEON(args *mat3F64ToF32Args) int64

// clut3DTetraF64NEON 使用ARM64 NEON指令集执行三维ICC查找表批量四面体插值
// 入参: args 输入输出通道指针、CLUT表指针、网格尺寸与步长参数结构体
//
//go:noescape
func clut3DTetraF64NEON(args *clut3DF64Args)

// fdctCol4F64NEON 使用ARM64 NEON指令集2列并行执行双精度4行逐列正向DCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
//
//go:noescape
func fdctCol4F64NEON(args *fdctColF64Args)

// fdctLeeSplitF64NEON 使用ARM64 NEON指令集2列并行执行双精度大尺寸正向DCT的Lee偶奇行分解
// 入参: args 源矩阵、偶奇目标矩阵、余弦缩放表、半行数、列数与未归一化标志参数结构体
//
//go:noescape
func fdctLeeSplitF64NEON(args *fdctLeeSplitF64Args)

// fdctLeeMergeF64NEON 使用ARM64 NEON指令集2列并行执行双精度大尺寸正向DCT的Lee偶奇行合并
// 入参: args 偶奇输入矩阵、目标矩阵、半行数与列数参数结构体
//
//go:noescape
func fdctLeeMergeF64NEON(args *fdctLeeMergeF64Args)

// xybToSRGBFusedNEON 使用ARM64 NEON单趟寄存器融合将XYB三通道就地转换为sRGB，遇超大或非有限数时返回已完成像素数
// 入参: args 三通道切片指针、长度、偏置与已缩放Opsin逆矩阵参数结构体
// 返回: int64 向量主循环已完成处理的像素数
//
//go:noescape
func xybToSRGBFusedNEON(args *xybRowArgs) int64

// packFloat32ToRGB8NEON 使用ARM64 NEON双精度精确量化打包单精度三通道为24位RGB或BGR字节行
// 入参: args 源三通道指针、目标字节指针与像素数参数结构体
// 返回: int64 向量主循环已完成处理的像素数
//
//go:noescape
func packFloat32ToRGB8NEON(args *packFloat32RowArgs) int64

// clut4DF64NEON 使用ARM64 NEON指令集执行四维ICC查找表批量四线性张量积插值
// 入参: args 四输入三或四输出通道指针、CLUT表指针、网格尺寸与步长参数结构体
//
//go:noescape
func clut4DF64NEON(args *clut4DF64Args)

// gaborishRowSIMD 调用ARM64 NEON实现执行Gaborish单行卷积
// 入参: args 行指针、长度与卷积权重参数结构体
func gaborishRowSIMD(args *gaborishRowArgs) {
	gaborishRowNEON(args)
}

// epfSADHorizVert3ChSIMD 调用ARM64 NEON实现执行三通道水平垂直加权SAD计算
// 入参: args 源行指针、目标H/V行指针与通道权重参数结构体
func epfSADHorizVert3ChSIMD(args *epfSADHVArgs) {
	epfSADHorizVert3ChNEON(args)
}

// epfStep1Row3ChSIMD 调用ARM64 NEON实现执行EPF Step1三通道单行滤波
// 入参: args 源行指针、H/V行指针、逆强度表与输出行指针参数结构体
func epfStep1Row3ChSIMD(args *epfStep1Row3ChArgs) {
	epfStep1Row3ChNEON(args)
}

// epfStep2Row3ChSIMD 调用ARM64 NEON实现执行EPF Step2三通道单行滤波
// 入参: args 源行指针、逆强度表、通道权重与输出行指针参数结构体
func epfStep2Row3ChSIMD(args *epfStep2Row3ChArgs) {
	epfStep2Row3ChNEON(args)
}

// epfStep0Row3ChSIMD 调用ARM64 NEON实现执行EPF Step0三通道单行滤波
// 入参: args 7行源指针表、逆强度表、通道权重与输出行指针参数结构体
func epfStep0Row3ChSIMD(args *epfStep0Row3ChArgs) {
	epfStep0Row3ChNEON(args)
}

// idct2D8x8F32SIMD 调用ARM64 NEON实现执行单精度8x8二维IDCT
// 入参: args 输入输出与常量表参数结构体
func idct2D8x8F32SIMD(args *idctColF32Args) {
	idct2D8x8F32NEON(args)
}

// idctCol16F32SIMD 按列对齐调用ARM64 NEON或纯Go实现执行单精度16行逐列IDCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func idctCol16F32SIMD(args *idctColF32Args) {
	if args.cols > 0 && (args.cols&3) == 0 {
		idctCol16F32NEON(args)
		return
	}
	idctCol16F32Go(args)
}

// idctCol32F32SIMD 按列对齐调用ARM64 NEON或纯Go实现执行单精度32行逐列IDCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func idctCol32F32SIMD(args *idctColF32Args) {
	if args.cols > 0 && (args.cols&3) == 0 {
		idctCol32F32NEON(args)
		return
	}
	idctCol32F32Go(args)
}

// idct2D8x8F64SIMD 调用ARM64 NEON实现执行双精度8x8二维IDCT
// 入参: args 输入输出与常量表参数结构体
func idct2D8x8F64SIMD(args *idctColF64Args) {
	idct2D8x8F64NEON(args)
}

// idctCol16F64SIMD 按列对齐调用ARM64 NEON或纯Go实现执行双精度16行逐列IDCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func idctCol16F64SIMD(args *idctColF64Args) {
	if args.cols > 0 && (args.cols&1) == 0 {
		idctCol16F64NEON(args)
		return
	}
	idctCol16F64Go(args)
}

// idctCol32F64SIMD 按列对齐调用ARM64 NEON或纯Go实现执行双精度32行逐列IDCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func idctCol32F64SIMD(args *idctColF64Args) {
	if args.cols > 0 && (args.cols&1) == 0 {
		idctCol32F64NEON(args)
		return
	}
	idctCol32F64Go(args)
}

// xybToLinearSRGBSIMD 调用ARM64 NEON实现执行XYB至线性sRGB转换
// 入参: args 三通道切片指针、长度、偏置与已缩放Opsin逆矩阵参数结构体
func xybToLinearSRGBSIMD(args *xybRowArgs) {
	xybToLinearSRGBNEON(args)
}

// ycbcrToRGBSIMD 调用ARM64 NEON实现执行YCbCr至RGB转换
// 入参: args 三通道切片指针与长度参数结构体
func ycbcrToRGBSIMD(args *ycbcrRowArgs) {
	ycbcrToRGBNEON(args)
}

// srgbOETFSliceSIMD 调用ARM64 NEON实现执行sRGB光电传递函数转换，尾段或特殊值自动回退纯Go处理
// 入参: args 单精度切片指针与长度参数结构体
func srgbOETFSliceSIMD(args *srgbSliceArgs) {
	if args.n <= 0 {
		return
	}
	if args.n >= 4 {
		done := srgbOETFNEON(args)
		if done >= args.n {
			return
		}
		tail := srgbSliceArgs{plane: (*float32)(unsafe.Add(unsafe.Pointer(args.plane), uintptr(done)*4)), n: args.n - done}
		srgbOETFSliceGo(&tail)
		return
	}
	srgbOETFSliceGo(args)
}

// srgbEOTFSliceSIMD 调用ARM64 NEON实现执行sRGB电光传递函数转换，尾段或特殊值自动回退纯Go处理
// 入参: args 单精度切片指针与长度参数结构体
func srgbEOTFSliceSIMD(args *srgbSliceArgs) {
	if args.n <= 0 {
		return
	}
	if args.n >= 4 {
		done := srgbEOTFNEON(args)
		if done >= args.n {
			return
		}
		tail := srgbSliceArgs{plane: (*float32)(unsafe.Add(unsafe.Pointer(args.plane), uintptr(done)*4)), n: args.n - done}
		srgbEOTFSliceGo(&tail)
		return
	}
	srgbEOTFSliceGo(args)
}

// idctCol4F32SIMD 按列对齐调用ARM64 NEON或纯Go实现执行单精度4行逐列IDCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func idctCol4F32SIMD(args *idctColF32Args) {
	if args.cols > 0 && (args.cols&3) == 0 {
		idctCol4F32NEON(args)
		return
	}
	idctCol4F32Go(args)
}

// idctCol8F32SIMD 按列对齐调用ARM64 NEON或纯Go实现执行单精度8行逐列IDCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func idctCol8F32SIMD(args *idctColF32Args) {
	if args.cols > 0 && (args.cols&3) == 0 {
		idctCol8F32NEON(args)
		return
	}
	idctCol8F32Go(args)
}

// packFloat32ToNRGBA8SIMD 调用ARM64 NEON实现执行单精度RGB(A)到NRGBA8行打包
// 入参: args 源通道指针、目标字节指针与像素数参数结构体
func packFloat32ToNRGBA8SIMD(args *packFloat32RowArgs) {
	if args.n <= 0 {
		return
	}
	if args.n >= 4 {
		a := *args
		a.premul = 0
		done := packFloat32ToNRGBA8NEON(&a)
		if done >= args.n {
			return
		}
		tail := packFloat32RowArgs{
			r:   (*float32)(unsafe.Add(unsafe.Pointer(args.r), uintptr(done)*4)),
			g:   (*float32)(unsafe.Add(unsafe.Pointer(args.g), uintptr(done)*4)),
			b:   (*float32)(unsafe.Add(unsafe.Pointer(args.b), uintptr(done)*4)),
			dst: (*byte)(unsafe.Add(unsafe.Pointer(args.dst), uintptr(done)*4)),
			n:   args.n - done,
		}
		if args.a != nil {
			tail.a = (*float32)(unsafe.Add(unsafe.Pointer(args.a), uintptr(done)*4))
		}
		packFloat32ToNRGBA8Go(&tail)
		return
	}
	packFloat32ToNRGBA8Go(args)
}

// packFloat32ToRGBA8SIMD 调用ARM64 NEON实现执行单精度预乘RGBA到RGBA8行打包
// 入参: args 源通道指针、目标字节指针与像素数参数结构体
func packFloat32ToRGBA8SIMD(args *packFloat32RowArgs) {
	if args.n <= 0 {
		return
	}
	if args.n >= 4 && args.a != nil {
		a := *args
		a.premul = 1
		done := packFloat32ToNRGBA8NEON(&a)
		if done >= args.n {
			return
		}
		tail := packFloat32RowArgs{
			r:      (*float32)(unsafe.Add(unsafe.Pointer(args.r), uintptr(done)*4)),
			g:      (*float32)(unsafe.Add(unsafe.Pointer(args.g), uintptr(done)*4)),
			b:      (*float32)(unsafe.Add(unsafe.Pointer(args.b), uintptr(done)*4)),
			a:      (*float32)(unsafe.Add(unsafe.Pointer(args.a), uintptr(done)*4)),
			dst:    (*byte)(unsafe.Add(unsafe.Pointer(args.dst), uintptr(done)*4)),
			n:      args.n - done,
			premul: 1,
		}
		packFloat32ToRGBA8Go(&tail)
		return
	}
	packFloat32ToRGBA8Go(args)
}

// packFloat32ToGray8SIMD 调用ARM64 NEON实现执行单精度灰度到Gray8行打包
// 入参: args 源通道指针、目标字节指针与像素数参数结构体
func packFloat32ToGray8SIMD(args *packFloat32RowArgs) {
	if args.n <= 0 {
		return
	}
	if args.n >= 4 {
		done := packFloat32ToGray8NEON(args)
		if done >= args.n {
			return
		}
		tail := packFloat32RowArgs{
			r:   (*float32)(unsafe.Add(unsafe.Pointer(args.r), uintptr(done)*4)),
			dst: (*byte)(unsafe.Add(unsafe.Pointer(args.dst), uintptr(done))),
			n:   args.n - done,
		}
		packFloat32ToGray8Go(&tail)
		return
	}
	packFloat32ToGray8Go(args)
}

// packFloat32ToNRGBA64SIMD 调用ARM64 NEON实现执行单精度RGB(A)到大端NRGBA64或RGBA64行打包
// 入参: args 源通道指针、目标字节指针、像素数与预乘标志参数结构体
func packFloat32ToNRGBA64SIMD(args *packFloat32RowArgs) {
	if args.n <= 0 {
		return
	}
	if args.n >= 4 {
		done := packFloat32ToNRGBA64NEON(args)
		if done >= args.n {
			return
		}
		tail := packFloat32RowArgs{
			r:      (*float32)(unsafe.Add(unsafe.Pointer(args.r), uintptr(done)*4)),
			g:      (*float32)(unsafe.Add(unsafe.Pointer(args.g), uintptr(done)*4)),
			b:      (*float32)(unsafe.Add(unsafe.Pointer(args.b), uintptr(done)*4)),
			dst:    (*byte)(unsafe.Add(unsafe.Pointer(args.dst), uintptr(done)*8)),
			n:      args.n - done,
			premul: args.premul,
		}
		if args.a != nil {
			tail.a = (*float32)(unsafe.Add(unsafe.Pointer(args.a), uintptr(done)*4))
		}
		packFloat32ToNRGBA64Go(&tail)
		return
	}
	packFloat32ToNRGBA64Go(args)
}

// scaleXYBPlanesSIMD 调用ARM64 NEON实现执行XYB到ScaledXYB缩放
// 入参: args 三通道切片指针与长度参数结构体
func scaleXYBPlanesSIMD(args *scaleXYBArgs) {
	if args.n <= 0 {
		return
	}
	if args.n >= 4 {
		done := scaleXYBPlanesNEON(args)
		if done >= args.n {
			return
		}
		tail := scaleXYBArgs{
			x: (*float32)(unsafe.Add(unsafe.Pointer(args.x), uintptr(done)*4)),
			y: (*float32)(unsafe.Add(unsafe.Pointer(args.y), uintptr(done)*4)),
			b: (*float32)(unsafe.Add(unsafe.Pointer(args.b), uintptr(done)*4)),
			n: args.n - done,
		}
		scaleXYBPlanesGo(&tail)
		return
	}
	scaleXYBPlanesGo(args)
}

// unscaleXYBPlanesSIMD 调用ARM64 NEON实现执行ScaledXYB到XYB反缩放
// 入参: args 三通道切片指针与长度参数结构体
func unscaleXYBPlanesSIMD(args *scaleXYBArgs) {
	if args.n <= 0 {
		return
	}
	if args.n >= 4 {
		done := unscaleXYBPlanesNEON(args)
		if done >= args.n {
			return
		}
		tail := scaleXYBArgs{
			x: (*float32)(unsafe.Add(unsafe.Pointer(args.x), uintptr(done)*4)),
			y: (*float32)(unsafe.Add(unsafe.Pointer(args.y), uintptr(done)*4)),
			b: (*float32)(unsafe.Add(unsafe.Pointer(args.b), uintptr(done)*4)),
			n: args.n - done,
		}
		unscaleXYBPlanesGo(&tail)
		return
	}
	unscaleXYBPlanesGo(args)
}

// upsampleH2xRowSIMD 调用ARM64 NEON实现执行单行中段水平2倍上采样
// 入参: args 源中段指针、目标指针与源像素数参数结构体
func upsampleH2xRowSIMD(args *upsampleH2xRowArgs) {
	if args.n <= 0 {
		return
	}
	if args.n >= 4 {
		done := upsampleH2xRowNEON(args)
		if done >= args.n {
			return
		}
		tail := upsampleH2xRowArgs{
			src: (*float32)(unsafe.Add(unsafe.Pointer(args.src), uintptr(done)*4)),
			dst: (*float32)(unsafe.Add(unsafe.Pointer(args.dst), uintptr(done)*8)),
			n:   args.n - done,
		}
		upsampleH2xRowGo(&tail)
		return
	}
	upsampleH2xRowGo(args)
}

// upsampleV2xRowSIMD 调用ARM64 NEON实现执行垂直2倍双行上采样
// 入参: args 上中下三源行指针、目标双行指针与宽度参数结构体
func upsampleV2xRowSIMD(args *upsampleV2xRowArgs) {
	if args.n <= 0 {
		return
	}
	if args.n >= 4 {
		done := upsampleV2xRowNEON(args)
		if done >= args.n {
			return
		}
		tail := upsampleV2xRowArgs{
			rA: (*float32)(unsafe.Add(unsafe.Pointer(args.rA), uintptr(done)*4)),
			rB: (*float32)(unsafe.Add(unsafe.Pointer(args.rB), uintptr(done)*4)),
			rC: (*float32)(unsafe.Add(unsafe.Pointer(args.rC), uintptr(done)*4)),
			n:  args.n - done,
		}
		if args.d0 != nil {
			tail.d0 = (*float32)(unsafe.Add(unsafe.Pointer(args.d0), uintptr(done)*4))
		}
		if args.d1 != nil {
			tail.d1 = (*float32)(unsafe.Add(unsafe.Pointer(args.d1), uintptr(done)*4))
		}
		upsampleV2xRowGo(&tail)
		return
	}
	upsampleV2xRowGo(args)
}

// inverseRCTSIMD 调用ARM64 NEON实现执行Modular可逆颜色逆变换
// 入参: args 输入三通道、输出三通道、像素数与变换类型参数结构体
func inverseRCTSIMD(args *inverseRCTArgs) {
	if args.n <= 0 {
		return
	}
	if args.n >= 4 {
		done := inverseRCTNEON(args)
		if done >= args.n {
			return
		}
		off := uintptr(done) * 4
		tail := inverseRCTArgs{
			c0:  (*int32)(unsafe.Add(unsafe.Pointer(args.c0), off)),
			c1:  (*int32)(unsafe.Add(unsafe.Pointer(args.c1), off)),
			c2:  (*int32)(unsafe.Add(unsafe.Pointer(args.c2), off)),
			o0:  (*int32)(unsafe.Add(unsafe.Pointer(args.o0), off)),
			o1:  (*int32)(unsafe.Add(unsafe.Pointer(args.o1), off)),
			o2:  (*int32)(unsafe.Add(unsafe.Pointer(args.o2), off)),
			n:   args.n - done,
			typ: args.typ,
		}
		inverseRCTGo(&tail)
		return
	}
	inverseRCTGo(args)
}

// vertISqueezeRowSIMD 调用ARM64 NEON实现执行垂直逆Squeeze单行重建
// 入参: args 均值行、残差行、下均值行、上重建行、双目标行指针与宽度参数结构体
func vertISqueezeRowSIMD(args *vertISqueezeRowArgs) {
	if args.n <= 0 {
		return
	}
	if args.n >= 4 {
		done := vertISqueezeRowNEON(args)
		if done >= args.n {
			return
		}
		off := uintptr(done) * 4
		tail := vertISqueezeRowArgs{
			r1:     (*int32)(unsafe.Add(unsafe.Pointer(args.r1), off)),
			r2:     (*int32)(unsafe.Add(unsafe.Pointer(args.r2), off)),
			r1Next: (*int32)(unsafe.Add(unsafe.Pointer(args.r1Next), off)),
			roTop:  (*int32)(unsafe.Add(unsafe.Pointer(args.roTop), off)),
			ro0:    (*int32)(unsafe.Add(unsafe.Pointer(args.ro0), off)),
			ro1:    (*int32)(unsafe.Add(unsafe.Pointer(args.ro1), off)),
			n:      args.n - done,
		}
		vertISqueezeRowGo(&tail)
		return
	}
	vertISqueezeRowGo(args)
}

// packInt32ToNRGBA8SIMD 调用ARM64 NEON实现执行int32 RGB(A)到8位NRGBA或预乘RGBA行打包
// 入参: args 源整数通道指针、目标字节指针、像素数与预乘标志参数结构体
func packInt32ToNRGBA8SIMD(args *packInt32RowArgs) {
	if args.n <= 0 {
		return
	}
	if args.n >= 4 {
		done := packInt32ToNRGBA8NEON(args)
		if done >= args.n {
			return
		}
		off := uintptr(done) * 4
		tail := packInt32RowArgs{
			r:      (*int32)(unsafe.Add(unsafe.Pointer(args.r), off)),
			g:      (*int32)(unsafe.Add(unsafe.Pointer(args.g), off)),
			b:      (*int32)(unsafe.Add(unsafe.Pointer(args.b), off)),
			dst:    (*byte)(unsafe.Add(unsafe.Pointer(args.dst), off)),
			n:      args.n - done,
			premul: args.premul,
		}
		if args.a != nil {
			tail.a = (*int32)(unsafe.Add(unsafe.Pointer(args.a), off))
		}
		packInt32ToNRGBA8Go(&tail)
		return
	}
	packInt32ToNRGBA8Go(args)
}

// horizISqueeze8RowsSIMD 调用ARM64 NEON执行8行并行水平逆Squeeze重建并返回已完成列数
// 入参: args 连续8行的均值指针、残差指针、目标指针与宽度参数结构体
// 返回: int 已完成处理的残差列数
func horizISqueeze8RowsSIMD(args *horizISqueezeRowsArgs) int {
	if args.w2 >= 4 && args.w1 >= 5 {
		return int(horizISqueeze8RowsNEON(args))
	}
	return 0
}

// invGaborishRowSIMD 调用ARM64 NEON实现执行逆Gaborish 5x5单行卷积
// 入参: args 5行源指针、目标指针、长度与对称核系数参数结构体
func invGaborishRowSIMD(args *invGaborishRowArgs) {
	invGaborishRowNEON(args)
}

// fdct2D8x8F64SIMD 调用ARM64 NEON实现执行双精度8x8二维正向DCT
// 入参: args 输入输出与常量表参数结构体
func fdct2D8x8F64SIMD(args *fdctColF64Args) {
	fdct2D8x8F64NEON(args)
}

// fdctCol8F64SIMD 按列对齐调用ARM64 NEON或纯Go实现执行双精度8行逐列正向DCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func fdctCol8F64SIMD(args *fdctColF64Args) {
	if args.cols > 0 && (args.cols&1) == 0 {
		fdctCol8F64NEON(args)
		return
	}
	fdctCol8F64Go(args)
}

// fdctCol16F64SIMD 按列对齐调用ARM64 NEON或纯Go实现执行双精度16行逐列正向DCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func fdctCol16F64SIMD(args *fdctColF64Args) {
	if args.cols > 0 && (args.cols&1) == 0 {
		fdctCol16F64NEON(args)
		return
	}
	fdctCol16F64Go(args)
}

// fdctCol32F64SIMD 按列对齐调用ARM64 NEON或纯Go实现执行双精度32行逐列正向DCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func fdctCol32F64SIMD(args *fdctColF64Args) {
	if args.cols > 0 && (args.cols&1) == 0 {
		fdctCol32F64NEON(args)
		return
	}
	fdctCol32F64Go(args)
}

// linearSRGBToXYBSIMD 调用ARM64 NEON实现执行线性sRGB至XYB转换，尾段或特殊值自动回退纯Go处理
// 入参: args 输入输出平面指针、长度、缩放矩阵与偏置参数结构体
func linearSRGBToXYBSIMD(args *linearSRGBToXYBArgs) {
	if args.n <= 0 {
		return
	}
	if args.n >= 2 {
		done := linearSRGBToXYBNEON(args)
		if done >= args.n {
			return
		}
		off := uintptr(done) * 4
		tail := *args
		tail.r = (*float32)(unsafe.Add(unsafe.Pointer(args.r), off))
		tail.g = (*float32)(unsafe.Add(unsafe.Pointer(args.g), off))
		tail.b = (*float32)(unsafe.Add(unsafe.Pointer(args.b), off))
		tail.xOut = (*float32)(unsafe.Add(unsafe.Pointer(args.xOut), off))
		tail.yOut = (*float32)(unsafe.Add(unsafe.Pointer(args.yOut), off))
		tail.bOut = (*float32)(unsafe.Add(unsafe.Pointer(args.bOut), off))
		tail.n = args.n - done
		linearSRGBToXYBGo(&tail)
		return
	}
	linearSRGBToXYBGo(args)
}

// rgbToYCbCrSIMD 调用ARM64 NEON实现执行RGB至JXL YCbCr转换
// 入参: args 输入RGB指针、输出Cb/Y/Cr指针与长度参数结构体
func rgbToYCbCrSIMD(args *rgbToYCbCrArgs) {
	if args.n <= 0 {
		return
	}
	if args.n >= 2 {
		done := rgbToYCbCrNEON(args)
		if done >= args.n {
			return
		}
		off := uintptr(done) * 4
		tail := rgbToYCbCrArgs{
			r:  (*float32)(unsafe.Add(unsafe.Pointer(args.r), off)),
			g:  (*float32)(unsafe.Add(unsafe.Pointer(args.g), off)),
			b:  (*float32)(unsafe.Add(unsafe.Pointer(args.b), off)),
			cb: (*float32)(unsafe.Add(unsafe.Pointer(args.cb), off)),
			y:  (*float32)(unsafe.Add(unsafe.Pointer(args.y), off)),
			cr: (*float32)(unsafe.Add(unsafe.Pointer(args.cr), off)),
			n:  args.n - done,
		}
		rgbToYCbCrGo(&tail)
		return
	}
	rgbToYCbCrGo(args)
}

// vertFSqueezeAvgRowSIMD 调用ARM64 NEON实现执行垂直正向Squeeze单行均值计算
// 入参: args 两源行指针、目标均值行指针与宽度参数结构体
func vertFSqueezeAvgRowSIMD(args *vertFSqueezeAvgRowArgs) {
	if args.n <= 0 {
		return
	}
	if args.n >= 4 {
		done := vertFSqueezeAvgRowNEON(args)
		if done >= args.n {
			return
		}
		off := uintptr(done) * 4
		tail := vertFSqueezeAvgRowArgs{
			s0: (*int32)(unsafe.Add(unsafe.Pointer(args.s0), off)),
			s1: (*int32)(unsafe.Add(unsafe.Pointer(args.s1), off)),
			r1: (*int32)(unsafe.Add(unsafe.Pointer(args.r1), off)),
			n:  args.n - done,
		}
		vertFSqueezeAvgRowGo(&tail)
		return
	}
	vertFSqueezeAvgRowGo(args)
}

// vertFSqueezeResRowSIMD 调用ARM64 NEON实现执行垂直正向Squeeze单行残差计算
// 入参: args 两源行、当前均值、下一均值、上方源行与目标残差行指针参数结构体
func vertFSqueezeResRowSIMD(args *vertFSqueezeResRowArgs) {
	if args.n <= 0 {
		return
	}
	if args.n >= 4 {
		done := vertFSqueezeResRowNEON(args)
		if done >= args.n {
			return
		}
		off := uintptr(done) * 4
		tail := vertFSqueezeResRowArgs{
			s0:     (*int32)(unsafe.Add(unsafe.Pointer(args.s0), off)),
			s1:     (*int32)(unsafe.Add(unsafe.Pointer(args.s1), off)),
			r1:     (*int32)(unsafe.Add(unsafe.Pointer(args.r1), off)),
			r1Next: (*int32)(unsafe.Add(unsafe.Pointer(args.r1Next), off)),
			top:    (*int32)(unsafe.Add(unsafe.Pointer(args.top), off)),
			r2:     (*int32)(unsafe.Add(unsafe.Pointer(args.r2), off)),
			n:      args.n - done,
		}
		vertFSqueezeResRowGo(&tail)
		return
	}
	vertFSqueezeResRowGo(args)
}

// horizFSqueezeAvgRowSIMD 调用ARM64 NEON实现执行水平正向Squeeze单行均值计算
// 入参: args 源行指针、目标均值行指针与残差宽度参数结构体
func horizFSqueezeAvgRowSIMD(args *horizFSqueezeAvgRowArgs) {
	if args.w2 <= 0 {
		return
	}
	if args.w2 >= 4 {
		done := horizFSqueezeAvgRowNEON(args)
		if done >= args.w2 {
			return
		}
		tail := horizFSqueezeAvgRowArgs{
			src: (*int32)(unsafe.Add(unsafe.Pointer(args.src), uintptr(done)*8)),
			r1:  (*int32)(unsafe.Add(unsafe.Pointer(args.r1), uintptr(done)*4)),
			w2:  args.w2 - done,
		}
		horizFSqueezeAvgRowGo(&tail)
		return
	}
	horizFSqueezeAvgRowGo(args)
}

// horizFSqueezeResRowSIMD 调用ARM64 NEON实现执行水平正向Squeeze内区单行残差计算
// 入参: args 源行内区指针、均值行内区指针、目标残差指针与元素数参数结构体
func horizFSqueezeResRowSIMD(args *horizFSqueezeResRowArgs) {
	if args.n <= 0 {
		return
	}
	if args.n >= 4 {
		done := horizFSqueezeResRowNEON(args)
		if done >= args.n {
			return
		}
		tail := horizFSqueezeResRowArgs{
			src: (*int32)(unsafe.Add(unsafe.Pointer(args.src), uintptr(done)*8)),
			r1:  (*int32)(unsafe.Add(unsafe.Pointer(args.r1), uintptr(done)*4)),
			r2:  (*int32)(unsafe.Add(unsafe.Pointer(args.r2), uintptr(done)*4)),
			n:   args.n - done,
		}
		horizFSqueezeResRowGo(&tail)
		return
	}
	horizFSqueezeResRowGo(args)
}

// idctLeeSplitF32SIMD 按列对齐调用ARM64 NEON或纯Go实现执行单精度Lee偶奇行分解
// 入参: args 源矩阵指针、偶奇目标指针、半行数与列数参数结构体
func idctLeeSplitF32SIMD(args *idctLeeSplitF32Args) {
	if args.half > 0 && args.cols > 0 && (args.cols&3) == 0 {
		idctLeeSplitF32NEON(args)
		return
	}
	idctLeeSplitF32Go(args)
}

// idctLeeMergeF32SIMD 按列对齐调用ARM64 NEON或纯Go实现执行单精度Lee蝶形合并
// 入参: args 偶奇输入指针、目标矩阵指针、余弦倒数表、半行数与列数参数结构体
func idctLeeMergeF32SIMD(args *idctLeeMergeF32Args) {
	if args.half > 0 && args.cols > 0 && (args.cols&3) == 0 {
		idctLeeMergeF32NEON(args)
		return
	}
	idctLeeMergeF32Go(args)
}

// upsample5x5RowSIMD 调用ARM64 NEON实现执行5x5非可分离上采样内区单源行卷积
// 入参: args 5源行内区指针、目标指针、展平核表、目标字节跨度、源像素数、上采样倍率与输出行数参数结构体
func upsample5x5RowSIMD(args *upsample5x5RowArgs) {
	if args.nSrc <= 0 || args.dstRows <= 0 {
		return
	}
	if args.nSrc >= 4 && (args.factor == 2 || args.factor == 4 || args.factor == 8) {
		done := upsample5x5RowNEON(args)
		if done >= args.nSrc {
			return
		}
		tail := *args
		off := uintptr(done) * 4
		for dy := range 5 {
			tail.rows[dy] = (*float32)(unsafe.Add(unsafe.Pointer(args.rows[dy]), off))
		}
		tail.dst = (*float32)(unsafe.Add(unsafe.Pointer(args.dst), uintptr(done*args.factor)*4))
		tail.nSrc = args.nSrc - done
		upsample5x5RowGo(&tail)
		return
	}
	upsample5x5RowGo(args)
}

// applyMat3RowSIMD 调用ARM64 NEON实现以双精度执行三通道3x3矩阵乘
// 入参: args 三通道切片指针、像素数与3x3双精度矩阵参数结构体
func applyMat3RowSIMD(args *mat3RowArgs) {
	if args.n <= 0 {
		return
	}
	if args.n >= 2 {
		done := applyMat3RowNEON(args)
		if done >= args.n {
			return
		}
		off := uintptr(done) * 4
		tail := *args
		tail.r = (*float32)(unsafe.Add(unsafe.Pointer(args.r), off))
		tail.g = (*float32)(unsafe.Add(unsafe.Pointer(args.g), off))
		tail.b = (*float32)(unsafe.Add(unsafe.Pointer(args.b), off))
		tail.n = args.n - done
		applyMat3RowGo(&tail)
		return
	}
	applyMat3RowGo(args)
}

// mergeLinearGrayRowSIMD 调用ARM64 NEON实现以双精度执行线性RGB至灰度合并
// 入参: args 三通道切片指针与像素数参数结构体
func mergeLinearGrayRowSIMD(args *mergeLinearGrayArgs) {
	if args.n <= 0 {
		return
	}
	if args.n >= 2 {
		done := mergeLinearGrayRowNEON(args)
		if done >= args.n {
			return
		}
		off := uintptr(done) * 4
		tail := mergeLinearGrayArgs{
			r: (*float32)(unsafe.Add(unsafe.Pointer(args.r), off)),
			g: (*float32)(unsafe.Add(unsafe.Pointer(args.g), off)),
			b: (*float32)(unsafe.Add(unsafe.Pointer(args.b), off)),
			n: args.n - done,
		}
		mergeLinearGrayRowGo(&tail)
		return
	}
	mergeLinearGrayRowGo(args)
}

// epfSADHorizVert1ChSIMD 调用ARM64 NEON实现执行单通道水平垂直加权SAD计算
// 入参: args 源行指针、目标H/V行指针、长度与单通道总权重参数结构体
func epfSADHorizVert1ChSIMD(args *epfSADHV1ChArgs) {
	epfSADHorizVert1ChNEON(args)
}

// epfStep0Row1ChSIMD 调用ARM64 NEON实现执行EPF Step0单通道单行滤波
// 入参: args 7行源指针表、逆强度表、输出行指针、邻域偏移表与像素数参数结构体
func epfStep0Row1ChSIMD(args *epfStep0Row1ChArgs) {
	epfStep0Row1ChNEON(args)
}

// epfStep1Row1ChSIMD 调用ARM64 NEON实现执行EPF Step1单通道单行滤波
// 入参: args 源行指针、H/V行指针、逆强度表、输出行指针与像素数参数结构体
func epfStep1Row1ChSIMD(args *epfStep1Row1ChArgs) {
	epfStep1Row1ChNEON(args)
}

// epfStep2Row1ChSIMD 调用ARM64 NEON实现执行EPF Step2单通道单行滤波
// 入参: args 源行指针、逆强度表、输出行指针与像素数参数结构体
func epfStep2Row1ChSIMD(args *epfStep2Row1ChArgs) {
	epfStep2Row1ChNEON(args)
}

// mat3F64InPlaceSIMD 调用ARM64 NEON实现就地执行双精度三通道3x3矩阵乘
// 入参: args 双精度三通道指针、像素数与3x3双精度矩阵参数结构体
func mat3F64InPlaceSIMD(args *mat3F64Args) {
	if args.n <= 0 {
		return
	}
	if args.n >= 2 {
		done := mat3F64InPlaceNEON(args)
		if done >= args.n {
			return
		}
		off := uintptr(done) * 8
		tail := *args
		tail.x = (*float64)(unsafe.Add(unsafe.Pointer(args.x), off))
		tail.y = (*float64)(unsafe.Add(unsafe.Pointer(args.y), off))
		tail.z = (*float64)(unsafe.Add(unsafe.Pointer(args.z), off))
		tail.n = args.n - done
		mat3F64InPlaceGo(&tail)
		return
	}
	mat3F64InPlaceGo(args)
}

// mat3F32ToF64SIMD 调用ARM64 NEON实现执行单精度至双精度三通道3x3矩阵乘
// 入参: args 单精度源通道、双精度目标通道、像素数与3x3双精度矩阵参数结构体
func mat3F32ToF64SIMD(args *mat3F32ToF64Args) {
	if args.n <= 0 {
		return
	}
	if args.n >= 2 {
		done := mat3F32ToF64NEON(args)
		if done >= args.n {
			return
		}
		off4 := uintptr(done) * 4
		off8 := uintptr(done) * 8
		tail := *args
		tail.r = (*float32)(unsafe.Add(unsafe.Pointer(args.r), off4))
		tail.g = (*float32)(unsafe.Add(unsafe.Pointer(args.g), off4))
		tail.b = (*float32)(unsafe.Add(unsafe.Pointer(args.b), off4))
		tail.x = (*float64)(unsafe.Add(unsafe.Pointer(args.x), off8))
		tail.y = (*float64)(unsafe.Add(unsafe.Pointer(args.y), off8))
		tail.z = (*float64)(unsafe.Add(unsafe.Pointer(args.z), off8))
		tail.n = args.n - done
		mat3F32ToF64Go(&tail)
		return
	}
	mat3F32ToF64Go(args)
}

// mat3F64ToF32SIMD 调用ARM64 NEON实现执行双精度至单精度三通道3x3矩阵乘
// 入参: args 双精度源通道、单精度目标通道、像素数与3x3双精度矩阵参数结构体
func mat3F64ToF32SIMD(args *mat3F64ToF32Args) {
	if args.n <= 0 {
		return
	}
	if args.n >= 2 {
		done := mat3F64ToF32NEON(args)
		if done >= args.n {
			return
		}
		off4 := uintptr(done) * 4
		off8 := uintptr(done) * 8
		tail := *args
		tail.x = (*float64)(unsafe.Add(unsafe.Pointer(args.x), off8))
		tail.y = (*float64)(unsafe.Add(unsafe.Pointer(args.y), off8))
		tail.z = (*float64)(unsafe.Add(unsafe.Pointer(args.z), off8))
		tail.r = (*float32)(unsafe.Add(unsafe.Pointer(args.r), off4))
		tail.g = (*float32)(unsafe.Add(unsafe.Pointer(args.g), off4))
		tail.b = (*float32)(unsafe.Add(unsafe.Pointer(args.b), off4))
		tail.n = args.n - done
		mat3F64ToF32Go(&tail)
		return
	}
	mat3F64ToF32Go(args)
}

// clut3DTetraF64SIMD 调用ARM64 NEON实现执行三维ICC查找表批量四面体插值
// 入参: args 输入输出通道指针、CLUT表指针、网格尺寸与步长参数结构体
func clut3DTetraF64SIMD(args *clut3DF64Args) {
	if args.n <= 0 {
		return
	}
	if args.outCh == 3 || args.outCh == 4 {
		clut3DTetraF64NEON(args)
		return
	}
	clut3DTetraF64Go(args)
}

// clut4DF64SIMD 调用ARM64 NEON实现执行四维ICC查找表批量四线性张量积插值
// 入参: args 四输入三或四输出通道指针、CLUT表指针、网格尺寸与步长参数结构体
func clut4DF64SIMD(args *clut4DF64Args) {
	if args.n <= 0 {
		return
	}
	if args.outCh == 3 || args.outCh == 4 {
		clut4DF64NEON(args)
		return
	}
	clut4DF64Go(args)
}

// xybToSRGBFusedSIMD 调用ARM64 NEON单趟寄存器融合实现将XYB三通道就地转换为sRGB
// 入参: args 三通道切片指针、长度、偏置与已缩放Opsin逆矩阵参数结构体
func xybToSRGBFusedSIMD(args *xybRowArgs) {
	if args.n <= 0 {
		return
	}
	if args.n >= 4 {
		done := xybToSRGBFusedNEON(args)
		if done >= args.n {
			return
		}
		tail := *args
		off := uintptr(done) * 4
		tail.x = (*float32)(unsafe.Add(unsafe.Pointer(args.x), off))
		tail.y = (*float32)(unsafe.Add(unsafe.Pointer(args.y), off))
		tail.b = (*float32)(unsafe.Add(unsafe.Pointer(args.b), off))
		tail.n = args.n - done
		xybToSRGBFusedGo(&tail)
		return
	}
	xybToSRGBFusedGo(args)
}

// fdctCol4F64SIMD 按列对齐调用ARM64 NEON或纯Go实现执行双精度4行逐列正向DCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func fdctCol4F64SIMD(args *fdctColF64Args) {
	if args.cols > 0 && (args.cols&1) == 0 {
		fdctCol4F64NEON(args)
		return
	}
	fdctCol4F64Go(args)
}

// fdctLeeSplitF64SIMD 按列对齐调用ARM64 NEON或纯Go实现执行双精度Lee偶奇行分解
// 入参: args 源矩阵、偶奇目标矩阵、余弦缩放表、半行数、列数与未归一化标志参数结构体
func fdctLeeSplitF64SIMD(args *fdctLeeSplitF64Args) {
	if args.cols > 0 && (args.cols&1) == 0 {
		fdctLeeSplitF64NEON(args)
		return
	}
	fdctLeeSplitF64Go(args)
}

// fdctLeeMergeF64SIMD 按列对齐调用ARM64 NEON或纯Go实现执行双精度Lee偶奇行合并
// 入参: args 偶奇输入矩阵、目标矩阵、半行数与列数参数结构体
func fdctLeeMergeF64SIMD(args *fdctLeeMergeF64Args) {
	if args.cols > 0 && (args.cols&1) == 0 {
		fdctLeeMergeF64NEON(args)
		return
	}
	fdctLeeMergeF64Go(args)
}

// packFloat32ToRGB8SIMD 调用ARM64 NEON实现执行单精度三通道到24位RGB或BGR行打包
// 入参: args 源三通道指针、目标字节指针与像素数参数结构体
func packFloat32ToRGB8SIMD(args *packFloat32RowArgs) {
	if args.n <= 0 {
		return
	}
	if args.n >= 4 {
		done := packFloat32ToRGB8NEON(args)
		if done >= args.n {
			return
		}
		off4 := uintptr(done) * 4
		tail := packFloat32RowArgs{
			r:   (*float32)(unsafe.Add(unsafe.Pointer(args.r), off4)),
			g:   (*float32)(unsafe.Add(unsafe.Pointer(args.g), off4)),
			b:   (*float32)(unsafe.Add(unsafe.Pointer(args.b), off4)),
			dst: (*byte)(unsafe.Add(unsafe.Pointer(args.dst), uintptr(done)*3)),
			n:   args.n - done,
		}
		packFloat32ToRGB8Go(&tail)
		return
	}
	packFloat32ToRGB8Go(args)
}

// transposeRectF32NEON 使用ARM64 NEON指令集按4x4分块将单精度矩阵转置写入目标矩阵
// 入参: args 源指针、目标指针、源行数与源列数参数结构体
//
//go:noescape
func transposeRectF32NEON(args *transposeF32Args)

// transposeRectF32SIMD 调用ARM64 NEON或纯Go实现执行单精度矩形矩阵分块转置
// 入参: args 源指针、目标指针、源行数与源列数参数结构体
func transposeRectF32SIMD(args *transposeF32Args) {
	if args.rows <= 0 || args.cols <= 0 {
		return
	}
	if args.rows >= 4 && args.cols >= 4 {
		transposeRectF32NEON(args)
		if (args.rows&3) != 0 || (args.cols&3) != 0 {
			transposeRectF32TailGo(args)
		}
		return
	}
	transposeRectF32Go(args)
}

// fdct2D8x8F32StridedNEON 使用ARM64 NEON指令集4列并行按源步长直读并执行单精度8x8二维正向DCT
// 入参: args 源块指针、目标指针、常量表与源行字节步长参数结构体
//
//go:noescape
func fdct2D8x8F32StridedNEON(args *fdctColF32Args)

// fdctCol4F32NEON 使用ARM64 NEON指令集4列并行执行单精度4行逐列正向DCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
//
//go:noescape
func fdctCol4F32NEON(args *fdctColF32Args)

// fdctCol8F32NEON 使用ARM64 NEON指令集4列并行执行单精度8行逐列正向DCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
//
//go:noescape
func fdctCol8F32NEON(args *fdctColF32Args)

// fdctCol16F32NEON 使用ARM64 NEON指令集4列并行执行单精度16行逐列正向DCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
//
//go:noescape
func fdctCol16F32NEON(args *fdctColF32Args)

// fdctCol32F32NEON 使用ARM64 NEON指令集4列并行执行单精度32行逐列正向DCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
//
//go:noescape
func fdctCol32F32NEON(args *fdctColF32Args)

// quantizeACBlockF32NEON 使用ARM64 NEON指令集4路并行执行单精度交流系数CfL融合与死区快速量化
// 入参: args 输入输出切片指针、元素数、步长倒数、CfL系数与死区分界阈值参数结构体
// 返回: int64 位0表示存在快速区非零系数，位1表示存在需慢路径精算的大系数哨兵
//
//go:noescape
func quantizeACBlockF32NEON(args *quantACBlockF32Args) int64

// fdct2D8x8F32StridedSIMD 调用ARM64 NEON实现执行带源步长单精度8x8二维正向DCT
// 入参: args 源块指针、目标指针、常量表与源行字节步长参数结构体
func fdct2D8x8F32StridedSIMD(args *fdctColF32Args) {
	fdct2D8x8F32StridedNEON(args)
}

// fdctCol4F32SIMD 按列对齐调用ARM64 NEON或纯Go实现执行单精度4行逐列正向DCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func fdctCol4F32SIMD(args *fdctColF32Args) {
	if args.cols > 0 && (args.cols&3) == 0 {
		fdctCol4F32NEON(args)
		return
	}
	fdctCol4F32Go(args)
}

// fdctCol8F32SIMD 按列对齐调用ARM64 NEON或纯Go实现执行单精度8行逐列正向DCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func fdctCol8F32SIMD(args *fdctColF32Args) {
	if args.cols > 0 && (args.cols&3) == 0 {
		fdctCol8F32NEON(args)
		return
	}
	fdctCol8F32Go(args)
}

// fdctCol16F32SIMD 按列对齐调用ARM64 NEON或纯Go实现执行单精度16行逐列正向DCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func fdctCol16F32SIMD(args *fdctColF32Args) {
	if args.cols > 0 && (args.cols&3) == 0 {
		fdctCol16F32NEON(args)
		return
	}
	fdctCol16F32Go(args)
}

// fdctCol32F32SIMD 按列对齐调用ARM64 NEON或纯Go实现执行单精度32行逐列正向DCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func fdctCol32F32SIMD(args *fdctColF32Args) {
	if args.cols > 0 && (args.cols&3) == 0 {
		fdctCol32F32NEON(args)
		return
	}
	fdctCol32F32Go(args)
}

// quantizeACBlockF32SIMD 按长度与阈值合法性调用ARM64 NEON 4路死区量化或纯Go实现
// 入参: args 输入输出切片指针、元素数、步长倒数、CfL系数与死区分界阈值参数结构体
// 返回: int64 位0表示存在快速区非零系数，位1表示存在需慢路径精算的大系数哨兵
func quantizeACBlockF32SIMD(args *quantACBlockF32Args) int64 {
	if args.n > 0 && (args.n&3) == 0 && args.t01 < args.deadZone && args.t12 >= args.deadZone && args.t12 < 1.5 {
		return quantizeACBlockF32NEON(args)
	}
	return quantizeACBlockF32Go(args)
}
