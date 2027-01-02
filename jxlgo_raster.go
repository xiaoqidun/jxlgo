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
	"image/color"
	"math"
	"math/bits"
	"runtime"
)

// fusedSrcXYBRaw等常量定义64行分带单趟sRGB融合打包支持的源色彩模式
const (
	fusedSrcXYBRaw uint8 = iota
	fusedSrcXYBScaled
	fusedSrcLinearSRGB
	fusedSrcSRGB
)

// u8Inv255F32 静态预计算8位无符号像素值归一化至[0,1]单精度浮点查表
var u8Inv255F32 = buildU8Inv255F32()

// Raster 表示解码或待编码的高精度多通道像素平面
// ColorChannels为主色彩通道数（灰度为1，彩色为3），Planes按主通道在前、扩展通道在后排列
// FloatSample为假且IntPlanes非空时，IntPlanes保存精确原始整数样本，ToneMapping与OpsinInverseMatrix保留HDR与XYB色彩元数据
type Raster struct {
	Width              int
	Height             int
	ColorChannels      int
	BitDepth           BitDepth
	ColorEncoding      ColorEncoding
	ICCProfile         []byte
	ToneMapping        ToneMapping
	OpsinInverseMatrix OpsinInverseMatrix
	ExtraChannels      []ExtraChannelInfo
	Planes             [][]float32
	IntPlanes          [][]int32
}

// packGrayPrep 保存PackTo将RGB转换为灰度时循环外预计算的色彩与亮度权重参数
type packGrayPrep struct {
	wr              float64
	wg              float64
	wb              float64
	intensityTarget float32
	xybScale        float64
	xybBias         [3]float64
	xybCB           [3]float64
	xybLW           [3]float64
	mtrc            *iccMatrixTRC
	mtrcLW          [3]float64
	hasCICP         bool
	cicpCE          ColorEncoding
}

// fusedSRGBConfig 封装64行分带多核单趟sRGB融合打包的源平面、色彩参数与Alpha变换配置
type fusedSRGBConfig struct {
	w               int
	h               int
	rPlane          []float32
	gPlane          []float32
	bPlane          []float32
	aPlane          []float32
	srcMode         uint8
	srcGray         bool
	dstGray         bool
	highDepth       bool
	unpremulBefore  bool
	repremulAfter   bool
	unpremulAfter   bool
	outPremul       bool
	inPlace         bool
	oim             OpsinInverseMatrix
	intensityTarget float32
}

// NewRaster 按指定宽高、色彩通道数和扩展通道信息分配浮点像素平面
// 入参: width 图像宽度, height 图像高度, colorChannels 主色彩通道数（1或3）, extra 扩展通道信息列表
// 返回: *Raster 新分配的光栅对象, error 尺寸或通道数非法时返回错误
func NewRaster(width, height, colorChannels int, extra []ExtraChannelInfo) (*Raster, error) {
	if width <= 0 || height <= 0 {
		return nil, formatErr("raster", "invalid raster dimensions")
	}
	if colorChannels != 1 && colorChannels != 3 {
		return nil, formatErr("raster", "color channels must be 1 or 3")
	}
	hi, nPixU := bits.Mul(uint(width), uint(height))
	maxIntU := uint(int(^uint(0) >> 1))
	if hi != 0 || nPixU > maxIntU {
		return nil, formatErr("raster", "raster pixel count overflow")
	}
	total := colorChannels + len(extra)
	nPix := int(nPixU)
	planes := make([][]float32, total)
	for i := range total {
		planes[i] = make([]float32, nPix)
	}
	ecCopy := append([]ExtraChannelInfo(nil), extra...)
	return &Raster{
		Width:         width,
		Height:        height,
		ColorChannels: colorChannels,
		BitDepth:      BitDepth{BitsPerSample: 8},
		ColorEncoding: defaultColorEncoding(colorChannels == 1),
		ExtraChannels: ecCopy,
		Planes:        planes,
	}, nil
}

// packFusedSRGBChunk 在单趟L1缓存窗口内完成像素块的解预乘、XYB变换、sRGB OETF、重预乘与SIMD打包写出
// 入参: cfg 融合打包配置, baseXYB 预计算XYB行参数, dstPix 目标像素字节区间, p0 像素起始索引, cnt 像素数量, workBuf 每核复用的工作缓冲切片（允许原地模式为nil）
func packFusedSRGBChunk(cfg *fusedSRGBConfig, baseXYB xybRowArgs, dstPix []byte, p0, cnt int, workBuf []float32) {
	p1 := p0 + cnt
	var aSub []float32
	var aPtr *float32
	if cfg.aPlane != nil {
		aSub = cfg.aPlane[p0:p1]
		aPtr = &aSub[0]
	}
	if cfg.srcGray {
		var workR []float32
		if cfg.inPlace {
			workR = cfg.rPlane[p0:p1]
		} else {
			workR = workBuf[:cnt]
			copy(workR, cfg.rPlane[p0:p1])
		}
		if cfg.unpremulBefore && aSub != nil {
			for i := range cnt {
				if a := aSub[i]; a > 1e-6 {
					workR[i] /= a
				} else {
					workR[i] = 0
				}
			}
		}
		if cfg.srcMode == fusedSrcLinearSRGB {
			sa := srgbSliceArgs{plane: &workR[0], n: int64(cnt)}
			srgbOETFSliceSIMD(&sa)
		}
		if cfg.repremulAfter && aSub != nil {
			for i := range cnt {
				workR[i] *= aSub[i]
			}
		} else if cfg.unpremulAfter && aSub != nil {
			for i := range cnt {
				if a := aSub[i]; a > 1e-6 {
					workR[i] /= a
				} else {
					workR[i] = 0
				}
			}
		}
		if cfg.dstGray && aSub == nil {
			if cfg.highDepth {
				for i := range cnt {
					v := floatToUint16(workR[i])
					dstPix[i*2] = byte(v >> 8)
					dstPix[i*2+1] = byte(v)
				}
				return
			}
			pa := packFloat32RowArgs{r: &workR[0], dst: &dstPix[0], n: int64(cnt)}
			packFloat32ToGray8SIMD(&pa)
			return
		}
		if cfg.highDepth {
			var pm int64
			if cfg.outPremul && aPtr != nil {
				pm = 1
			}
			pa := packFloat32RowArgs{r: &workR[0], g: &workR[0], b: &workR[0], a: aPtr, dst: &dstPix[0], n: int64(cnt), premul: pm}
			packFloat32ToNRGBA64SIMD(&pa)
			return
		}
		if cfg.outPremul && aPtr != nil {
			pa := packFloat32RowArgs{r: &workR[0], g: &workR[0], b: &workR[0], a: aPtr, dst: &dstPix[0], n: int64(cnt), premul: 1}
			packFloat32ToRGBA8SIMD(&pa)
			return
		}
		pa := packFloat32RowArgs{r: &workR[0], g: &workR[0], b: &workR[0], a: aPtr, dst: &dstPix[0], n: int64(cnt)}
		packFloat32ToNRGBA8SIMD(&pa)
		return
	}
	var workR, workG, workB []float32
	if cfg.inPlace {
		workR = cfg.rPlane[p0:p1]
		workG = cfg.gPlane[p0:p1]
		workB = cfg.bPlane[p0:p1]
	} else {
		workR = workBuf[:cnt]
		workG = workBuf[cnt : cnt*2]
		workB = workBuf[cnt*2 : cnt*3]
		copy(workR, cfg.rPlane[p0:p1])
		copy(workG, cfg.gPlane[p0:p1])
		copy(workB, cfg.bPlane[p0:p1])
	}
	if cfg.unpremulBefore && aSub != nil {
		for i := range cnt {
			if a := aSub[i]; a > 1e-6 {
				workR[i] /= a
				workG[i] /= a
				workB[i] /= a
			} else {
				workR[i], workG[i], workB[i] = 0, 0, 0
			}
		}
	}
	if cfg.srcMode == fusedSrcXYBScaled {
		ua := scaleXYBArgs{x: &workR[0], y: &workG[0], b: &workB[0], n: int64(cnt)}
		unscaleXYBPlanesSIMD(&ua)
	}
	if !cfg.dstGray && (cfg.srcMode == fusedSrcXYBRaw || cfg.srcMode == fusedSrcXYBScaled) {
		xa := baseXYB
		xa.x = &workR[0]
		xa.y = &workG[0]
		xa.b = &workB[0]
		xa.n = int64(cnt)
		xybToSRGBFusedSIMD(&xa)
	} else {
		if cfg.srcMode == fusedSrcXYBRaw || cfg.srcMode == fusedSrcXYBScaled {
			xa := baseXYB
			xa.x = &workR[0]
			xa.y = &workG[0]
			xa.b = &workB[0]
			xa.n = int64(cnt)
			xybToLinearSRGBSIMD(&xa)
		}
		if cfg.dstGray {
			ga := mergeLinearGrayArgs{r: &workR[0], g: &workG[0], b: &workB[0], n: int64(cnt)}
			mergeLinearGrayRowSIMD(&ga)
			if cfg.srcMode != fusedSrcSRGB {
				sa := srgbSliceArgs{plane: &workR[0], n: int64(cnt)}
				srgbOETFSliceSIMD(&sa)
			}
			if cfg.repremulAfter && aSub != nil {
				for i := range cnt {
					workR[i] *= aSub[i]
				}
			} else if cfg.unpremulAfter && aSub != nil {
				for i := range cnt {
					if a := aSub[i]; a > 1e-6 {
						workR[i] /= a
					} else {
						workR[i] = 0
					}
				}
			}
			if aSub == nil {
				if cfg.highDepth {
					for i := range cnt {
						v := floatToUint16(workR[i])
						dstPix[i*2] = byte(v >> 8)
						dstPix[i*2+1] = byte(v)
					}
					return
				}
				pa := packFloat32RowArgs{r: &workR[0], dst: &dstPix[0], n: int64(cnt)}
				packFloat32ToGray8SIMD(&pa)
				return
			}
			if cfg.highDepth {
				var pm int64
				if cfg.outPremul {
					pm = 1
				}
				pa := packFloat32RowArgs{r: &workR[0], g: &workR[0], b: &workR[0], a: aPtr, dst: &dstPix[0], n: int64(cnt), premul: pm}
				packFloat32ToNRGBA64SIMD(&pa)
				return
			}
			if cfg.outPremul {
				pa := packFloat32RowArgs{r: &workR[0], g: &workR[0], b: &workR[0], a: aPtr, dst: &dstPix[0], n: int64(cnt), premul: 1}
				packFloat32ToRGBA8SIMD(&pa)
				return
			}
			pa := packFloat32RowArgs{r: &workR[0], g: &workR[0], b: &workR[0], a: aPtr, dst: &dstPix[0], n: int64(cnt)}
			packFloat32ToNRGBA8SIMD(&pa)
			return
		}
		if cfg.srcMode != fusedSrcSRGB {
			sa0 := srgbSliceArgs{plane: &workR[0], n: int64(cnt)}
			srgbOETFSliceSIMD(&sa0)
			sa1 := srgbSliceArgs{plane: &workG[0], n: int64(cnt)}
			srgbOETFSliceSIMD(&sa1)
			sa2 := srgbSliceArgs{plane: &workB[0], n: int64(cnt)}
			srgbOETFSliceSIMD(&sa2)
		}
	}
	if cfg.repremulAfter && aSub != nil {
		for i := range cnt {
			a := aSub[i]
			workR[i] *= a
			workG[i] *= a
			workB[i] *= a
		}
	} else if cfg.unpremulAfter && aSub != nil {
		for i := range cnt {
			if a := aSub[i]; a > 1e-6 {
				workR[i] /= a
				workG[i] /= a
				workB[i] /= a
			} else {
				workR[i], workG[i], workB[i] = 0, 0, 0
			}
		}
	}
	if cfg.highDepth {
		var pm int64
		if cfg.outPremul && aPtr != nil {
			pm = 1
		}
		pa := packFloat32RowArgs{r: &workR[0], g: &workG[0], b: &workB[0], a: aPtr, dst: &dstPix[0], n: int64(cnt), premul: pm}
		packFloat32ToNRGBA64SIMD(&pa)
		return
	}
	if cfg.outPremul && aPtr != nil {
		pa := packFloat32RowArgs{r: &workR[0], g: &workG[0], b: &workB[0], a: aPtr, dst: &dstPix[0], n: int64(cnt), premul: 1}
		packFloat32ToRGBA8SIMD(&pa)
		return
	}
	pa := packFloat32RowArgs{r: &workR[0], g: &workG[0], b: &workB[0], a: aPtr, dst: &dstPix[0], n: int64(cnt)}
	packFloat32ToNRGBA8SIMD(&pa)
}

// packFusedSRGBImage 按64行分带多核单趟L1缓存融合流水线直接产出标准库image.Image，避免整帧中间平面拷贝
// 入参: cfg 融合打包配置
// 返回: image.Image 打包完成的标准库图像
func packFusedSRGBImage(cfg fusedSRGBConfig) image.Image {
	rect := image.Rect(0, 0, cfg.w, cfg.h)
	var img image.Image
	var pix []byte
	var bpp int
	if cfg.dstGray && cfg.aPlane == nil {
		if cfg.highDepth {
			gi := image.NewGray16(rect)
			img, pix, bpp = gi, gi.Pix, 2
		} else {
			gi := image.NewGray(rect)
			img, pix, bpp = gi, gi.Pix, 1
		}
	} else if cfg.highDepth {
		if cfg.outPremul && cfg.aPlane != nil {
			ri := image.NewRGBA64(rect)
			img, pix, bpp = ri, ri.Pix, 8
		} else {
			ni := image.NewNRGBA64(rect)
			img, pix, bpp = ni, ni.Pix, 8
		}
	} else if cfg.outPremul && cfg.aPlane != nil {
		ri := image.NewRGBA(rect)
		img, pix, bpp = ri, ri.Pix, 4
	} else {
		ni := image.NewNRGBA(rect)
		img, pix, bpp = ni, ni.Pix, 4
	}
	var baseXYB xybRowArgs
	if cfg.srcMode == fusedSrcXYBRaw || cfg.srcMode == fusedSrcXYBScaled {
		baseXYB = prepareXYBRowArgs(cfg.oim, cfg.intensityTarget)
	}
	const (
		stripRows = 64
		chunkPix  = 2048
	)
	parallelRows(cfg.w, cfg.h, func(y0, y1 int) {
		var wb *float32Buf
		var workData []float32
		if !cfg.inPlace {
			need := chunkPix * 3
			if cfg.srcGray {
				need = chunkPix
			}
			wb = getFilterBuf(need)
			workData = wb.data
			defer putFilterBuf(wb)
		}
		for by := y0; by < y1; by += stripRows {
			ey := min(by+stripRows, y1)
			pStart := by * cfg.w
			pEnd := ey * cfg.w
			for p0 := pStart; p0 < pEnd; p0 += chunkPix {
				cnt := min(chunkPix, pEnd-p0)
				packFusedSRGBChunk(&cfg, baseXYB, pix[p0*bpp:(p0+cnt)*bpp], p0, cnt, workData)
			}
		}
	})
	return img
}

// isStdSRGBEncoding 判断色彩编码是否为标准D65/sRGB（或灰度）且使用指定传递函数
// 入参: ce 待检查的色彩编码配置, tf 期望传递函数（如TransferSRGB或TransferLinear）
// 返回: bool 是否匹配标准D65/sRGB编码
func isStdSRGBEncoding(ce ColorEncoding, tf TransferFunction) bool {
	if ce.WantICC || ce.HaveGamma || ce.TransferFunction != tf {
		return false
	}
	if ce.WhitePoint != 0 && ce.WhitePoint != WhitePointD65 {
		return false
	}
	if ce.ColorSpace == ColorSpaceGray {
		return true
	}
	return ce.ColorSpace == ColorSpaceRGB && (ce.Primaries == 0 || ce.Primaries == PrimariesSRGB)
}

// clampInt32ToU8 将int32样本钳制到0至255范围的uint8值
// 入参: v 原始整数样本值
// 返回: uint8 钳制后的8位无符号样本
func clampInt32ToU8(v int32) uint8 {
	if v <= 0 {
		return 0
	}
	if v >= 255 {
		return 255
	}
	return uint8(v)
}

// clampInt32ToU16 将int32样本钳制到0至65535范围的uint16值
// 入参: v 原始整数样本值
// 返回: uint16 钳制后的16位无符号样本
func clampInt32ToU16(v int32) uint16 {
	if v <= 0 {
		return 0
	}
	if v >= 65535 {
		return 65535
	}
	return uint16(v)
}

// parallelRows 按行区间将图像处理任务切分到多核并发执行，小图直接内联执行避免调度开销
// 入参: w 图像宽度, h 图像高度, fn 处理闭开行区间[y0,y1)的工作函数
func parallelRows(w, h int, fn func(y0, y1 int)) {
	nw := runtime.GOMAXPROCS(0)
	if nw <= 1 || w*h < 65536 || h < 32 {
		fn(0, h)
		return
	}
	if maxW := h / 16; nw > maxW {
		nw = maxW
	}
	runWorkerSlots(nw, func(i int) {
		y0 := i * h / nw
		y1 := (i + 1) * h / nw
		fn(y0, y1)
	})
}

// RasterFromImage 将标准库image.Image转换为高精度单套浮点平面Raster
// 入参: m 源标准库图像
// 返回: *Raster 转换后的高精度光栅, error 输入为空或范围无效时返回错误
func RasterFromImage(m image.Image) (*Raster, error) {
	return rasterFromImageMode(m, true, false)
}

// inspectImageMeta 零像素分配探测标准库image.Image的通道布局、位深与透明度元信息，供多帧编码预检使用
// 入参: m 源标准库图像
// 返回: *Raster 仅含元数据的轻量光栅壳（或非内建图像类型回退为完整光栅）, error 输入为空或越界时返回错误
func inspectImageMeta(m image.Image) (*Raster, error) {
	if m == nil {
		return nil, formatErr("raster", "nil image")
	}
	bounds := m.Bounds()
	w := bounds.Dx()
	h := bounds.Dy()
	if w <= 0 || h <= 0 {
		return nil, formatErr("raster", "empty image bounds")
	}
	hi, nPixU := bits.Mul(uint(w), uint(h))
	if hi != 0 || nPixU > uint(int(^uint(0)>>1)) {
		return nil, formatErr("raster", "image pixel count overflow")
	}
	switch img := m.(type) {
	case *image.Gray:
		if err := checkPixBounds(w, h, 1, bounds, img.Rect, img.Stride, len(img.Pix)); err != nil {
			return nil, err
		}
		return &Raster{
			Width:         w,
			Height:        h,
			ColorChannels: 1,
			BitDepth:      BitDepth{BitsPerSample: 8},
			ColorEncoding: defaultColorEncoding(true),
		}, nil
	case *image.Gray16:
		if err := checkPixBounds(w, h, 2, bounds, img.Rect, img.Stride, len(img.Pix)); err != nil {
			return nil, err
		}
		return &Raster{
			Width:         w,
			Height:        h,
			ColorChannels: 1,
			BitDepth:      BitDepth{BitsPerSample: 16},
			ColorEncoding: defaultColorEncoding(true),
		}, nil
	case *image.NRGBA:
		if err := checkPixBounds(w, h, 4, bounds, img.Rect, img.Stride, len(img.Pix)); err != nil {
			return nil, err
		}
		hasAlpha := false
		for y := range h {
			srcOff := (y+bounds.Min.Y-img.Rect.Min.Y)*img.Stride + (bounds.Min.X-img.Rect.Min.X)*4
			for x := range w {
				if img.Pix[srcOff+x*4+3] != 255 {
					hasAlpha = true
					break
				}
			}
			if hasAlpha {
				break
			}
		}
		var extra []ExtraChannelInfo
		if hasAlpha {
			extra = []ExtraChannelInfo{{Type: ExtraChannelAlpha, BitDepth: BitDepth{BitsPerSample: 8}}}
		}
		return &Raster{
			Width:         w,
			Height:        h,
			ColorChannels: 3,
			BitDepth:      BitDepth{BitsPerSample: 8},
			ColorEncoding: defaultColorEncoding(false),
			ExtraChannels: extra,
		}, nil
	case *image.RGBA:
		if err := checkPixBounds(w, h, 4, bounds, img.Rect, img.Stride, len(img.Pix)); err != nil {
			return nil, err
		}
		hasAlpha := false
		for y := range h {
			srcOff := (y+bounds.Min.Y-img.Rect.Min.Y)*img.Stride + (bounds.Min.X-img.Rect.Min.X)*4
			for x := range w {
				if img.Pix[srcOff+x*4+3] != 255 {
					hasAlpha = true
					break
				}
			}
			if hasAlpha {
				break
			}
		}
		var extra []ExtraChannelInfo
		if hasAlpha {
			extra = []ExtraChannelInfo{{Type: ExtraChannelAlpha, BitDepth: BitDepth{BitsPerSample: 8}, AlphaAssociated: true}}
		}
		return &Raster{
			Width:         w,
			Height:        h,
			ColorChannels: 3,
			BitDepth:      BitDepth{BitsPerSample: 8},
			ColorEncoding: defaultColorEncoding(false),
			ExtraChannels: extra,
		}, nil
	case *image.NRGBA64:
		if err := checkPixBounds(w, h, 8, bounds, img.Rect, img.Stride, len(img.Pix)); err != nil {
			return nil, err
		}
		hasAlpha := false
		for y := range h {
			srcOff := (y+bounds.Min.Y-img.Rect.Min.Y)*img.Stride + (bounds.Min.X-img.Rect.Min.X)*8
			for x := range w {
				if img.Pix[srcOff+x*8+6] != 255 || img.Pix[srcOff+x*8+7] != 255 {
					hasAlpha = true
					break
				}
			}
			if hasAlpha {
				break
			}
		}
		var extra []ExtraChannelInfo
		if hasAlpha {
			extra = []ExtraChannelInfo{{Type: ExtraChannelAlpha, BitDepth: BitDepth{BitsPerSample: 16}}}
		}
		return &Raster{
			Width:         w,
			Height:        h,
			ColorChannels: 3,
			BitDepth:      BitDepth{BitsPerSample: 16},
			ColorEncoding: defaultColorEncoding(false),
			ExtraChannels: extra,
		}, nil
	case *image.RGBA64:
		if err := checkPixBounds(w, h, 8, bounds, img.Rect, img.Stride, len(img.Pix)); err != nil {
			return nil, err
		}
		hasAlpha := false
		for y := range h {
			srcOff := (y+bounds.Min.Y-img.Rect.Min.Y)*img.Stride + (bounds.Min.X-img.Rect.Min.X)*8
			for x := range w {
				if img.Pix[srcOff+x*8+6] != 255 || img.Pix[srcOff+x*8+7] != 255 {
					hasAlpha = true
					break
				}
			}
			if hasAlpha {
				break
			}
		}
		var extra []ExtraChannelInfo
		if hasAlpha {
			extra = []ExtraChannelInfo{{Type: ExtraChannelAlpha, BitDepth: BitDepth{BitsPerSample: 16}, AlphaAssociated: true}}
		}
		return &Raster{
			Width:         w,
			Height:        h,
			ColorChannels: 3,
			BitDepth:      BitDepth{BitsPerSample: 16},
			ColorEncoding: defaultColorEncoding(false),
			ExtraChannels: extra,
		}, nil
	case *image.CMYK:
		if err := checkPixBounds(w, h, 4, bounds, img.Rect, img.Stride, len(img.Pix)); err != nil {
			return nil, err
		}
		return &Raster{
			Width:         w,
			Height:        h,
			ColorChannels: 3,
			BitDepth:      BitDepth{BitsPerSample: 8},
			ColorEncoding: defaultColorEncoding(false),
			ExtraChannels: []ExtraChannelInfo{{Type: ExtraChannelBlack, BitDepth: BitDepth{BitsPerSample: 8}}},
		}, nil
	case *image.YCbCr:
		if err := checkYCbCrBounds(img, bounds); err != nil {
			return nil, err
		}
		return &Raster{
			Width:         w,
			Height:        h,
			ColorChannels: 3,
			BitDepth:      BitDepth{BitsPerSample: 8},
			ColorEncoding: defaultColorEncoding(false),
		}, nil
	case *image.NYCbCrA:
		if err := checkYCbCrBounds(&img.YCbCr, bounds); err != nil {
			return nil, err
		}
		if err := checkPixBounds(w, h, 1, bounds, img.Rect, img.AStride, len(img.A)); err != nil {
			return nil, err
		}
		hasAlpha := false
		for y := range h {
			sy := y + bounds.Min.Y
			for x := range w {
				if img.A[img.AOffset(x+bounds.Min.X, sy)] != 255 {
					hasAlpha = true
					break
				}
			}
			if hasAlpha {
				break
			}
		}
		var extra []ExtraChannelInfo
		if hasAlpha {
			extra = []ExtraChannelInfo{{Type: ExtraChannelAlpha, BitDepth: BitDepth{BitsPerSample: 8}}}
		}
		return &Raster{
			Width:         w,
			Height:        h,
			ColorChannels: 3,
			BitDepth:      BitDepth{BitsPerSample: 8},
			ColorEncoding: defaultColorEncoding(false),
			ExtraChannels: extra,
		}, nil
	case *image.Paletted:
		if err := checkPixBounds(w, h, 1, bounds, img.Rect, img.Stride, len(img.Pix)); err != nil {
			return nil, err
		}
		if len(img.Palette) == 0 {
			return nil, formatErr("raster", "empty palette")
		}
		hasAlpha := false
		is8Bit := true
		for _, c := range img.Palette {
			var nc color.NRGBA64
			switch v := c.(type) {
			case nil:
			case color.NRGBA:
				nc = color.NRGBA64{
					R: uint16(v.R) * 0x101,
					G: uint16(v.G) * 0x101,
					B: uint16(v.B) * 0x101,
					A: uint16(v.A) * 0x101,
				}
			case color.NRGBA64:
				nc = v
			case color.Gray:
				g := uint16(v.Y) * 0x101
				nc = color.NRGBA64{R: g, G: g, B: g, A: 0xffff}
			case color.Gray16:
				nc = color.NRGBA64{R: v.Y, G: v.Y, B: v.Y, A: 0xffff}
			default:
				nc = color.NRGBA64Model.Convert(c).(color.NRGBA64)
			}
			if nc.A != 0xffff {
				hasAlpha = true
			}
			if (nc.R>>8) != (nc.R&0xff) || (nc.G>>8) != (nc.G&0xff) || (nc.B>>8) != (nc.B&0xff) || (nc.A>>8) != (nc.A&0xff) {
				is8Bit = false
			}
		}
		bps := uint32(16)
		if is8Bit {
			bps = 8
		}
		var extra []ExtraChannelInfo
		if hasAlpha {
			extra = []ExtraChannelInfo{{Type: ExtraChannelAlpha, BitDepth: BitDepth{BitsPerSample: bps}}}
		}
		return &Raster{
			Width:         w,
			Height:        h,
			ColorChannels: 3,
			BitDepth:      BitDepth{BitsPerSample: bps},
			ColorEncoding: defaultColorEncoding(false),
			ExtraChannels: extra,
		}, nil
	case *image.Alpha:
		if err := checkPixBounds(w, h, 1, bounds, img.Rect, img.Stride, len(img.Pix)); err != nil {
			return nil, err
		}
		hasAlpha := false
		for y := range h {
			srcOff := (y+bounds.Min.Y-img.Rect.Min.Y)*img.Stride + (bounds.Min.X - img.Rect.Min.X)
			for x := range w {
				if img.Pix[srcOff+x] != 255 {
					hasAlpha = true
					break
				}
			}
			if hasAlpha {
				break
			}
		}
		var extra []ExtraChannelInfo
		if hasAlpha {
			extra = []ExtraChannelInfo{{Type: ExtraChannelAlpha, BitDepth: BitDepth{BitsPerSample: 8}, AlphaAssociated: true}}
		}
		return &Raster{
			Width:         w,
			Height:        h,
			ColorChannels: 3,
			BitDepth:      BitDepth{BitsPerSample: 8},
			ColorEncoding: defaultColorEncoding(false),
			ExtraChannels: extra,
		}, nil
	case *image.Alpha16:
		if err := checkPixBounds(w, h, 2, bounds, img.Rect, img.Stride, len(img.Pix)); err != nil {
			return nil, err
		}
		hasAlpha := false
		for y := range h {
			srcOff := (y+bounds.Min.Y-img.Rect.Min.Y)*img.Stride + (bounds.Min.X-img.Rect.Min.X)*2
			for x := range w {
				if img.Pix[srcOff+x*2] != 255 || img.Pix[srcOff+x*2+1] != 255 {
					hasAlpha = true
					break
				}
			}
			if hasAlpha {
				break
			}
		}
		var extra []ExtraChannelInfo
		if hasAlpha {
			extra = []ExtraChannelInfo{{Type: ExtraChannelAlpha, BitDepth: BitDepth{BitsPerSample: 16}, AlphaAssociated: true}}
		}
		return &Raster{
			Width:         w,
			Height:        h,
			ColorChannels: 3,
			BitDepth:      BitDepth{BitsPerSample: 16},
			ColorEncoding: defaultColorEncoding(false),
			ExtraChannels: extra,
		}, nil
	default:
		hasAlpha := false
		is8Bit := true
		for y := range h {
			for x := range w {
				c := color.NRGBA64Model.Convert(m.At(bounds.Min.X+x, bounds.Min.Y+y)).(color.NRGBA64)
				if c.A != 0xffff {
					hasAlpha = true
				}
				if is8Bit && ((c.R>>8) != (c.R&0xff) || (c.G>>8) != (c.G&0xff) || (c.B>>8) != (c.B&0xff) || (c.A>>8) != (c.A&0xff)) {
					is8Bit = false
				}
			}
		}
		bps := uint32(16)
		if is8Bit {
			bps = 8
		}
		var extra []ExtraChannelInfo
		if hasAlpha {
			extra = []ExtraChannelInfo{{Type: ExtraChannelAlpha, BitDepth: BitDepth{BitsPerSample: bps}}}
		}
		return &Raster{
			Width:         w,
			Height:        h,
			ColorChannels: 3,
			BitDepth:      BitDepth{BitsPerSample: bps},
			ColorEncoding: defaultColorEncoding(false),
			ExtraChannels: extra,
		}, nil
	}
}

// rasterFromImageMode 按需仅分配浮点平面或整型单套平面将标准库image.Image转换为Raster
// 入参: m 源标准库图像, wantFloat 是否分配浮点Planes, wantInt 是否分配整型IntPlanes
// 返回: *Raster 构建完成的光栅对象, error 输入为空或范围无效时返回错误
func rasterFromImageMode(m image.Image, wantFloat, wantInt bool) (*Raster, error) {
	if m == nil {
		return nil, formatErr("raster", "nil image")
	}
	if !wantFloat && !wantInt {
		wantFloat = true
	}
	bounds := m.Bounds()
	w := bounds.Dx()
	h := bounds.Dy()
	if w <= 0 || h <= 0 {
		return nil, formatErr("raster", "empty image bounds")
	}
	hi, nPixU := bits.Mul(uint(w), uint(h))
	if hi != 0 || nPixU > uint(int(^uint(0)>>1)) {
		return nil, formatErr("raster", "image pixel count overflow")
	}
	nPix := int(nPixU)
	allocPlanes := func(ch int) ([][]float32, [][]int32) {
		var flt [][]float32
		var ip [][]int32
		if wantFloat {
			flt = make([][]float32, ch)
			for i := range ch {
				flt[i] = make([]float32, nPix)
			}
		}
		if wantInt {
			ip = make([][]int32, ch)
			for i := range ch {
				ip[i] = make([]int32, nPix)
			}
		}
		return flt, ip
	}
	switch img := m.(type) {
	case *image.Gray:
		if err := checkPixBounds(w, h, 1, bounds, img.Rect, img.Stride, len(img.Pix)); err != nil {
			return nil, err
		}
		planes, intPlanes := allocPlanes(1)
		const inv255 = 1.0 / 255.0
		if wantFloat && !wantInt {
			p0 := planes[0]
			for y := range h {
				srcOff := (y+bounds.Min.Y-img.Rect.Min.Y)*img.Stride + (bounds.Min.X - img.Rect.Min.X)
				dstOff := y * w
				for x := range w {
					p0[dstOff+x] = float32(img.Pix[srcOff+x]) * inv255
				}
			}
		} else if !wantFloat && wantInt {
			i0 := intPlanes[0]
			for y := range h {
				srcOff := (y+bounds.Min.Y-img.Rect.Min.Y)*img.Stride + (bounds.Min.X - img.Rect.Min.X)
				dstOff := y * w
				for x := range w {
					i0[dstOff+x] = int32(img.Pix[srcOff+x])
				}
			}
		} else {
			p0, i0 := planes[0], intPlanes[0]
			for y := range h {
				srcOff := (y+bounds.Min.Y-img.Rect.Min.Y)*img.Stride + (bounds.Min.X - img.Rect.Min.X)
				dstOff := y * w
				for x := range w {
					v := img.Pix[srcOff+x]
					i0[dstOff+x] = int32(v)
					p0[dstOff+x] = float32(v) * inv255
				}
			}
		}
		return &Raster{
			Width:         w,
			Height:        h,
			ColorChannels: 1,
			BitDepth:      BitDepth{BitsPerSample: 8},
			ColorEncoding: defaultColorEncoding(true),
			Planes:        planes,
			IntPlanes:     intPlanes,
		}, nil
	case *image.Gray16:
		if err := checkPixBounds(w, h, 2, bounds, img.Rect, img.Stride, len(img.Pix)); err != nil {
			return nil, err
		}
		planes, intPlanes := allocPlanes(1)
		const inv65535 = 1.0 / 65535.0
		if wantFloat && !wantInt {
			p0 := planes[0]
			for y := range h {
				srcOff := (y+bounds.Min.Y-img.Rect.Min.Y)*img.Stride + (bounds.Min.X-img.Rect.Min.X)*2
				dstOff := y * w
				for x := range w {
					v := uint16(img.Pix[srcOff+x*2])<<8 | uint16(img.Pix[srcOff+x*2+1])
					p0[dstOff+x] = float32(v) * inv65535
				}
			}
		} else if !wantFloat && wantInt {
			i0 := intPlanes[0]
			for y := range h {
				srcOff := (y+bounds.Min.Y-img.Rect.Min.Y)*img.Stride + (bounds.Min.X-img.Rect.Min.X)*2
				dstOff := y * w
				for x := range w {
					v := uint16(img.Pix[srcOff+x*2])<<8 | uint16(img.Pix[srcOff+x*2+1])
					i0[dstOff+x] = int32(v)
				}
			}
		} else {
			p0, i0 := planes[0], intPlanes[0]
			for y := range h {
				srcOff := (y+bounds.Min.Y-img.Rect.Min.Y)*img.Stride + (bounds.Min.X-img.Rect.Min.X)*2
				dstOff := y * w
				for x := range w {
					v := uint16(img.Pix[srcOff+x*2])<<8 | uint16(img.Pix[srcOff+x*2+1])
					i0[dstOff+x] = int32(v)
					p0[dstOff+x] = float32(v) * inv65535
				}
			}
		}
		return &Raster{
			Width:         w,
			Height:        h,
			ColorChannels: 1,
			BitDepth:      BitDepth{BitsPerSample: 16},
			ColorEncoding: defaultColorEncoding(true),
			Planes:        planes,
			IntPlanes:     intPlanes,
		}, nil
	case *image.NRGBA:
		if err := checkPixBounds(w, h, 4, bounds, img.Rect, img.Stride, len(img.Pix)); err != nil {
			return nil, err
		}
		hasAlpha := false
		for y := range h {
			srcOff := (y+bounds.Min.Y-img.Rect.Min.Y)*img.Stride + (bounds.Min.X-img.Rect.Min.X)*4
			for x := range w {
				if img.Pix[srcOff+x*4+3] != 255 {
					hasAlpha = true
					break
				}
			}
			if hasAlpha {
				break
			}
		}
		return rasterFromRGBA8(w, h, bounds, img.Rect, img.Stride, img.Pix, hasAlpha, false, wantFloat, wantInt), nil
	case *image.RGBA:
		if err := checkPixBounds(w, h, 4, bounds, img.Rect, img.Stride, len(img.Pix)); err != nil {
			return nil, err
		}
		hasAlpha := false
		for y := range h {
			srcOff := (y+bounds.Min.Y-img.Rect.Min.Y)*img.Stride + (bounds.Min.X-img.Rect.Min.X)*4
			for x := range w {
				if img.Pix[srcOff+x*4+3] != 255 {
					hasAlpha = true
					break
				}
			}
			if hasAlpha {
				break
			}
		}
		return rasterFromRGBA8(w, h, bounds, img.Rect, img.Stride, img.Pix, hasAlpha, hasAlpha, wantFloat, wantInt), nil
	case *image.NRGBA64:
		if err := checkPixBounds(w, h, 8, bounds, img.Rect, img.Stride, len(img.Pix)); err != nil {
			return nil, err
		}
		hasAlpha := false
		for y := range h {
			srcOff := (y+bounds.Min.Y-img.Rect.Min.Y)*img.Stride + (bounds.Min.X-img.Rect.Min.X)*8
			for x := range w {
				if img.Pix[srcOff+x*8+6] != 255 || img.Pix[srcOff+x*8+7] != 255 {
					hasAlpha = true
					break
				}
			}
			if hasAlpha {
				break
			}
		}
		return rasterFromRGBA16(w, h, bounds, img.Rect, img.Stride, img.Pix, hasAlpha, false, wantFloat, wantInt), nil
	case *image.RGBA64:
		if err := checkPixBounds(w, h, 8, bounds, img.Rect, img.Stride, len(img.Pix)); err != nil {
			return nil, err
		}
		hasAlpha := false
		for y := range h {
			srcOff := (y+bounds.Min.Y-img.Rect.Min.Y)*img.Stride + (bounds.Min.X-img.Rect.Min.X)*8
			for x := range w {
				if img.Pix[srcOff+x*8+6] != 255 || img.Pix[srcOff+x*8+7] != 255 {
					hasAlpha = true
					break
				}
			}
			if hasAlpha {
				break
			}
		}
		return rasterFromRGBA16(w, h, bounds, img.Rect, img.Stride, img.Pix, hasAlpha, hasAlpha, wantFloat, wantInt), nil
	case *image.CMYK:
		if err := checkPixBounds(w, h, 4, bounds, img.Rect, img.Stride, len(img.Pix)); err != nil {
			return nil, err
		}
		planes, intPlanes := allocPlanes(4)
		const inv255 = 1.0 / 255.0
		for y := range h {
			srcOff := (y+bounds.Min.Y-img.Rect.Min.Y)*img.Stride + (bounds.Min.X-img.Rect.Min.X)*4
			dstOff := y * w
			for x := range w {
				o := srcOff + x*4
				ic := 255 - int32(img.Pix[o])
				im := 255 - int32(img.Pix[o+1])
				iy := 255 - int32(img.Pix[o+2])
				ik := 255 - int32(img.Pix[o+3])
				if wantInt {
					intPlanes[0][dstOff+x] = ic
					intPlanes[1][dstOff+x] = im
					intPlanes[2][dstOff+x] = iy
					intPlanes[3][dstOff+x] = ik
				}
				if wantFloat {
					planes[0][dstOff+x] = float32(ic) * inv255
					planes[1][dstOff+x] = float32(im) * inv255
					planes[2][dstOff+x] = float32(iy) * inv255
					planes[3][dstOff+x] = float32(ik) * inv255
				}
			}
		}
		return &Raster{
			Width:         w,
			Height:        h,
			ColorChannels: 3,
			BitDepth:      BitDepth{BitsPerSample: 8},
			ColorEncoding: defaultColorEncoding(false),
			ExtraChannels: []ExtraChannelInfo{{
				Type:     ExtraChannelBlack,
				BitDepth: BitDepth{BitsPerSample: 8},
			}},
			Planes:    planes,
			IntPlanes: intPlanes,
		}, nil
	case *image.YCbCr:
		if err := checkYCbCrBounds(img, bounds); err != nil {
			return nil, err
		}
		planes, intPlanes := allocPlanes(3)
		const inv255 = 1.0 / 255.0
		for y := range h {
			sy := y + bounds.Min.Y
			dstOff := y * w
			for x := range w {
				sx := x + bounds.Min.X
				yi := img.YOffset(sx, sy)
				ci := img.COffset(sx, sy)
				rr, gg, bb := color.YCbCrToRGB(img.Y[yi], img.Cb[ci], img.Cr[ci])
				if wantInt {
					intPlanes[0][dstOff+x] = int32(rr)
					intPlanes[1][dstOff+x] = int32(gg)
					intPlanes[2][dstOff+x] = int32(bb)
				}
				if wantFloat {
					planes[0][dstOff+x] = float32(rr) * inv255
					planes[1][dstOff+x] = float32(gg) * inv255
					planes[2][dstOff+x] = float32(bb) * inv255
				}
			}
		}
		return &Raster{
			Width:         w,
			Height:        h,
			ColorChannels: 3,
			BitDepth:      BitDepth{BitsPerSample: 8},
			ColorEncoding: defaultColorEncoding(false),
			Planes:        planes,
			IntPlanes:     intPlanes,
		}, nil
	case *image.NYCbCrA:
		if err := checkYCbCrBounds(&img.YCbCr, bounds); err != nil {
			return nil, err
		}
		if err := checkPixBounds(w, h, 1, bounds, img.Rect, img.AStride, len(img.A)); err != nil {
			return nil, err
		}
		hasAlpha := false
		for y := range h {
			sy := y + bounds.Min.Y
			for x := range w {
				if img.A[img.AOffset(x+bounds.Min.X, sy)] != 255 {
					hasAlpha = true
					break
				}
			}
			if hasAlpha {
				break
			}
		}
		ch := 3
		var extra []ExtraChannelInfo
		if hasAlpha {
			ch = 4
			extra = []ExtraChannelInfo{{
				Type:     ExtraChannelAlpha,
				BitDepth: BitDepth{BitsPerSample: 8},
			}}
		}
		planes, intPlanes := allocPlanes(ch)
		const inv255 = 1.0 / 255.0
		for y := range h {
			sy := y + bounds.Min.Y
			dstOff := y * w
			for x := range w {
				sx := x + bounds.Min.X
				yi := img.YOffset(sx, sy)
				ci := img.COffset(sx, sy)
				rr, gg, bb := color.YCbCrToRGB(img.Y[yi], img.Cb[ci], img.Cr[ci])
				if wantInt {
					intPlanes[0][dstOff+x] = int32(rr)
					intPlanes[1][dstOff+x] = int32(gg)
					intPlanes[2][dstOff+x] = int32(bb)
				}
				if wantFloat {
					planes[0][dstOff+x] = float32(rr) * inv255
					planes[1][dstOff+x] = float32(gg) * inv255
					planes[2][dstOff+x] = float32(bb) * inv255
				}
				if hasAlpha {
					av := img.A[img.AOffset(sx, sy)]
					if wantInt {
						intPlanes[3][dstOff+x] = int32(av)
					}
					if wantFloat {
						planes[3][dstOff+x] = float32(av) * inv255
					}
				}
			}
		}
		return &Raster{
			Width:         w,
			Height:        h,
			ColorChannels: 3,
			BitDepth:      BitDepth{BitsPerSample: 8},
			ColorEncoding: defaultColorEncoding(false),
			ExtraChannels: extra,
			Planes:        planes,
			IntPlanes:     intPlanes,
		}, nil
	case *image.Paletted:
		if err := checkPixBounds(w, h, 1, bounds, img.Rect, img.Stride, len(img.Pix)); err != nil {
			return nil, err
		}
		if len(img.Palette) == 0 {
			return nil, formatErr("raster", "empty palette")
		}
		pal := make([]color.NRGBA64, len(img.Palette))
		hasAlpha := false
		is8Bit := true
		for i, c := range img.Palette {
			var nc color.NRGBA64
			switch v := c.(type) {
			case nil:
			case color.NRGBA:
				nc = color.NRGBA64{
					R: uint16(v.R) * 0x101,
					G: uint16(v.G) * 0x101,
					B: uint16(v.B) * 0x101,
					A: uint16(v.A) * 0x101,
				}
			case color.NRGBA64:
				nc = v
			case color.Gray:
				g := uint16(v.Y) * 0x101
				nc = color.NRGBA64{R: g, G: g, B: g, A: 0xffff}
			case color.Gray16:
				nc = color.NRGBA64{R: v.Y, G: v.Y, B: v.Y, A: 0xffff}
			default:
				nc = color.NRGBA64Model.Convert(c).(color.NRGBA64)
			}
			pal[i] = nc
			if nc.A != 0xffff {
				hasAlpha = true
			}
			if (nc.R>>8) != (nc.R&0xff) || (nc.G>>8) != (nc.G&0xff) || (nc.B>>8) != (nc.B&0xff) || (nc.A>>8) != (nc.A&0xff) {
				is8Bit = false
			}
		}
		ch := 3
		bps := uint32(16)
		if is8Bit {
			bps = 8
		}
		var extra []ExtraChannelInfo
		if hasAlpha {
			ch = 4
			extra = []ExtraChannelInfo{{
				Type:     ExtraChannelAlpha,
				BitDepth: BitDepth{BitsPerSample: bps},
			}}
		}
		planes, intPlanes := allocPlanes(ch)
		const inv65535 = 1.0 / 65535.0
		for y := range h {
			srcOff := (y+bounds.Min.Y-img.Rect.Min.Y)*img.Stride + (bounds.Min.X - img.Rect.Min.X)
			dstOff := y * w
			for x := range w {
				idx := int(img.Pix[srcOff+x])
				if idx >= len(pal) {
					return nil, formatErr("raster", "palette index out of range")
				}
				c := pal[idx]
				if wantInt {
					if is8Bit {
						intPlanes[0][dstOff+x] = int32(c.R >> 8)
						intPlanes[1][dstOff+x] = int32(c.G >> 8)
						intPlanes[2][dstOff+x] = int32(c.B >> 8)
					} else {
						intPlanes[0][dstOff+x] = int32(c.R)
						intPlanes[1][dstOff+x] = int32(c.G)
						intPlanes[2][dstOff+x] = int32(c.B)
					}
				}
				if wantFloat {
					planes[0][dstOff+x] = float32(c.R) * inv65535
					planes[1][dstOff+x] = float32(c.G) * inv65535
					planes[2][dstOff+x] = float32(c.B) * inv65535
				}
				if hasAlpha {
					if wantInt {
						if is8Bit {
							intPlanes[3][dstOff+x] = int32(c.A >> 8)
						} else {
							intPlanes[3][dstOff+x] = int32(c.A)
						}
					}
					if wantFloat {
						planes[3][dstOff+x] = float32(c.A) * inv65535
					}
				}
			}
		}
		return &Raster{
			Width:         w,
			Height:        h,
			ColorChannels: 3,
			BitDepth:      BitDepth{BitsPerSample: bps},
			ColorEncoding: defaultColorEncoding(false),
			ExtraChannels: extra,
			Planes:        planes,
			IntPlanes:     intPlanes,
		}, nil
	case *image.Alpha:
		if err := checkPixBounds(w, h, 1, bounds, img.Rect, img.Stride, len(img.Pix)); err != nil {
			return nil, err
		}
		hasAlpha := false
		for y := range h {
			srcOff := (y+bounds.Min.Y-img.Rect.Min.Y)*img.Stride + (bounds.Min.X - img.Rect.Min.X)
			for x := range w {
				if img.Pix[srcOff+x] != 255 {
					hasAlpha = true
					break
				}
			}
			if hasAlpha {
				break
			}
		}
		ch := 3
		var extra []ExtraChannelInfo
		if hasAlpha {
			ch = 4
			extra = []ExtraChannelInfo{{
				Type:            ExtraChannelAlpha,
				BitDepth:        BitDepth{BitsPerSample: 8},
				AlphaAssociated: true,
			}}
		}
		planes, intPlanes := allocPlanes(ch)
		const inv255 = 1.0 / 255.0
		for y := range h {
			srcOff := (y+bounds.Min.Y-img.Rect.Min.Y)*img.Stride + (bounds.Min.X - img.Rect.Min.X)
			dstOff := y * w
			for x := range w {
				av := img.Pix[srcOff+x]
				if wantInt {
					iv := int32(av)
					for c := range ch {
						intPlanes[c][dstOff+x] = iv
					}
				}
				if wantFloat {
					fv := float32(av) * inv255
					for c := range ch {
						planes[c][dstOff+x] = fv
					}
				}
			}
		}
		return &Raster{
			Width:         w,
			Height:        h,
			ColorChannels: 3,
			BitDepth:      BitDepth{BitsPerSample: 8},
			ColorEncoding: defaultColorEncoding(false),
			ExtraChannels: extra,
			Planes:        planes,
			IntPlanes:     intPlanes,
		}, nil
	case *image.Alpha16:
		if err := checkPixBounds(w, h, 2, bounds, img.Rect, img.Stride, len(img.Pix)); err != nil {
			return nil, err
		}
		hasAlpha := false
		for y := range h {
			srcOff := (y+bounds.Min.Y-img.Rect.Min.Y)*img.Stride + (bounds.Min.X-img.Rect.Min.X)*2
			for x := range w {
				if img.Pix[srcOff+x*2] != 255 || img.Pix[srcOff+x*2+1] != 255 {
					hasAlpha = true
					break
				}
			}
			if hasAlpha {
				break
			}
		}
		ch := 3
		var extra []ExtraChannelInfo
		if hasAlpha {
			ch = 4
			extra = []ExtraChannelInfo{{
				Type:            ExtraChannelAlpha,
				BitDepth:        BitDepth{BitsPerSample: 16},
				AlphaAssociated: true,
			}}
		}
		planes, intPlanes := allocPlanes(ch)
		const inv65535 = 1.0 / 65535.0
		for y := range h {
			srcOff := (y+bounds.Min.Y-img.Rect.Min.Y)*img.Stride + (bounds.Min.X-img.Rect.Min.X)*2
			dstOff := y * w
			for x := range w {
				av := uint16(img.Pix[srcOff+x*2])<<8 | uint16(img.Pix[srcOff+x*2+1])
				if wantInt {
					iv := int32(av)
					for c := range ch {
						intPlanes[c][dstOff+x] = iv
					}
				}
				if wantFloat {
					fv := float32(av) * inv65535
					for c := range ch {
						planes[c][dstOff+x] = fv
					}
				}
			}
		}
		return &Raster{
			Width:         w,
			Height:        h,
			ColorChannels: 3,
			BitDepth:      BitDepth{BitsPerSample: 16},
			ColorEncoding: defaultColorEncoding(false),
			ExtraChannels: extra,
			Planes:        planes,
			IntPlanes:     intPlanes,
		}, nil
	default:
		hasAlpha := false
		is8Bit := true
		planes, intPlanes := allocPlanes(4)
		const inv65535 = 1.0 / 65535.0
		for y := range h {
			dstOff := y * w
			for x := range w {
				c := color.NRGBA64Model.Convert(m.At(bounds.Min.X+x, bounds.Min.Y+y)).(color.NRGBA64)
				if c.A != 0xffff {
					hasAlpha = true
				}
				if is8Bit && ((c.R>>8) != (c.R&0xff) || (c.G>>8) != (c.G&0xff) || (c.B>>8) != (c.B&0xff) || (c.A>>8) != (c.A&0xff)) {
					is8Bit = false
				}
				if wantInt {
					intPlanes[0][dstOff+x] = int32(c.R)
					intPlanes[1][dstOff+x] = int32(c.G)
					intPlanes[2][dstOff+x] = int32(c.B)
					intPlanes[3][dstOff+x] = int32(c.A)
				}
				if wantFloat {
					planes[0][dstOff+x] = float32(c.R) * inv65535
					planes[1][dstOff+x] = float32(c.G) * inv65535
					planes[2][dstOff+x] = float32(c.B) * inv65535
					planes[3][dstOff+x] = float32(c.A) * inv65535
				}
			}
		}
		bps := uint32(16)
		if is8Bit {
			bps = 8
			if wantInt {
				lim := 4
				if !hasAlpha {
					lim = 3
				}
				for c := range lim {
					ip := intPlanes[c]
					for i := range nPix {
						ip[i] >>= 8
					}
				}
			}
		}
		var extra []ExtraChannelInfo
		if hasAlpha {
			extra = []ExtraChannelInfo{{
				Type:     ExtraChannelAlpha,
				BitDepth: BitDepth{BitsPerSample: bps},
			}}
		} else {
			if wantFloat {
				planes = planes[:3]
			}
			if wantInt {
				intPlanes = intPlanes[:3]
			}
		}
		return &Raster{
			Width:         w,
			Height:        h,
			ColorChannels: 3,
			BitDepth:      BitDepth{BitsPerSample: bps},
			ColorEncoding: defaultColorEncoding(false),
			ExtraChannels: extra,
			Planes:        planes,
			IntPlanes:     intPlanes,
		}, nil
	}
}

// packWriteSample 将单个浮点样本按目标采样类型与字节序写入字节切片并返回写入字节数
// 入参: buf 目标字节切片, v 浮点样本值, st 目标采样类型, bo 字节序
// 返回: int 实际写入字节数
func packWriteSample(buf []byte, v float32, st SampleType, bo binary.ByteOrder) int {
	switch st {
	case SampleUint8:
		buf[0] = floatToUint8(v)
		return 1
	case SampleUint16:
		bo.PutUint16(buf[:2], floatToUint16(v))
		return 2
	case SampleFloat16:
		bo.PutUint16(buf[:2], f32ToF16IEEE(v))
		return 2
	default:
		bo.PutUint32(buf[:4], math.Float32bits(v))
		return 4
	}
}

// packFloatFast 针对高频浮点到U8/U16/F32无复杂色彩与预乘变换的布局执行无闭包多核特化打包
// 入参: data 目标字节切片, w 图像宽度, h 图像高度, stride 行步长, rP 红色平面, gP 绿色平面, bP 蓝色平面, aP 可选Alpha平面, st 目标采样类型, layout 目标像素布局, bo 字节序
// 返回: bool 是否命中浮点特化快路径
func packFloatFast(data []byte, w, h, stride int, rP, gP, bP, aP []float32, st SampleType, layout PixelLayout, bo binary.ByteOrder) bool {
	switch st {
	case SampleUint8:
		switch layout {
		case PixelRGB:
			parallelRows(w, h, func(y0, y1 int) {
				if stride == w*3 {
					p0 := y0 * w
					pa := packFloat32RowArgs{r: &rP[p0], g: &gP[p0], b: &bP[p0], dst: &data[p0*3], n: int64((y1 - y0) * w)}
					packFloat32ToRGB8SIMD(&pa)
					return
				}
				for y := y0; y < y1; y++ {
					in := y * w
					pa := packFloat32RowArgs{r: &rP[in], g: &gP[in], b: &bP[in], dst: &data[y*stride], n: int64(w)}
					packFloat32ToRGB8SIMD(&pa)
				}
			})
			return true
		case PixelBGR:
			parallelRows(w, h, func(y0, y1 int) {
				if stride == w*3 {
					p0 := y0 * w
					pa := packFloat32RowArgs{r: &bP[p0], g: &gP[p0], b: &rP[p0], dst: &data[p0*3], n: int64((y1 - y0) * w)}
					packFloat32ToRGB8SIMD(&pa)
					return
				}
				for y := y0; y < y1; y++ {
					in := y * w
					pa := packFloat32RowArgs{r: &bP[in], g: &gP[in], b: &rP[in], dst: &data[y*stride], n: int64(w)}
					packFloat32ToRGB8SIMD(&pa)
				}
			})
			return true
		case PixelRGBA:
			parallelRows(w, h, func(y0, y1 int) {
				if stride == w*4 {
					p0 := y0 * w
					var aPtr *float32
					if aP != nil {
						aPtr = &aP[p0]
					}
					pa := packFloat32RowArgs{r: &rP[p0], g: &gP[p0], b: &bP[p0], a: aPtr, dst: &data[p0*4], n: int64((y1 - y0) * w)}
					packFloat32ToNRGBA8SIMD(&pa)
					return
				}
				for y := y0; y < y1; y++ {
					in := y * w
					var aPtr *float32
					if aP != nil {
						aPtr = &aP[in]
					}
					pa := packFloat32RowArgs{r: &rP[in], g: &gP[in], b: &bP[in], a: aPtr, dst: &data[y*stride], n: int64(w)}
					packFloat32ToNRGBA8SIMD(&pa)
				}
			})
			return true
		case PixelBGRA:
			parallelRows(w, h, func(y0, y1 int) {
				if stride == w*4 {
					p0 := y0 * w
					var aPtr *float32
					if aP != nil {
						aPtr = &aP[p0]
					}
					pa := packFloat32RowArgs{r: &bP[p0], g: &gP[p0], b: &rP[p0], a: aPtr, dst: &data[p0*4], n: int64((y1 - y0) * w)}
					packFloat32ToNRGBA8SIMD(&pa)
					return
				}
				for y := y0; y < y1; y++ {
					in := y * w
					var aPtr *float32
					if aP != nil {
						aPtr = &aP[in]
					}
					pa := packFloat32RowArgs{r: &bP[in], g: &gP[in], b: &rP[in], a: aPtr, dst: &data[y*stride], n: int64(w)}
					packFloat32ToNRGBA8SIMD(&pa)
				}
			})
			return true
		case PixelRGBX:
			parallelRows(w, h, func(y0, y1 int) {
				if stride == w*4 {
					p0 := y0 * w
					pa := packFloat32RowArgs{r: &rP[p0], g: &gP[p0], b: &bP[p0], dst: &data[p0*4], n: int64((y1 - y0) * w)}
					packFloat32ToNRGBA8SIMD(&pa)
					return
				}
				for y := y0; y < y1; y++ {
					in := y * w
					pa := packFloat32RowArgs{r: &rP[in], g: &gP[in], b: &bP[in], dst: &data[y*stride], n: int64(w)}
					packFloat32ToNRGBA8SIMD(&pa)
				}
			})
			return true
		case PixelBGRX:
			parallelRows(w, h, func(y0, y1 int) {
				if stride == w*4 {
					p0 := y0 * w
					pa := packFloat32RowArgs{r: &bP[p0], g: &gP[p0], b: &rP[p0], dst: &data[p0*4], n: int64((y1 - y0) * w)}
					packFloat32ToNRGBA8SIMD(&pa)
					return
				}
				for y := y0; y < y1; y++ {
					in := y * w
					pa := packFloat32RowArgs{r: &bP[in], g: &gP[in], b: &rP[in], dst: &data[y*stride], n: int64(w)}
					packFloat32ToNRGBA8SIMD(&pa)
				}
			})
			return true
		case PixelGray:
			parallelRows(w, h, func(y0, y1 int) {
				if stride == w {
					p0 := y0 * w
					pa := packFloat32RowArgs{r: &rP[p0], dst: &data[p0], n: int64((y1 - y0) * w)}
					packFloat32ToGray8SIMD(&pa)
					return
				}
				for y := y0; y < y1; y++ {
					pa := packFloat32RowArgs{r: &rP[y*w], dst: &data[y*stride], n: int64(w)}
					packFloat32ToGray8SIMD(&pa)
				}
			})
			return true
		}
	case SampleUint16:
		switch layout {
		case PixelRGB:
			parallelRows(w, h, func(y0, y1 int) {
				for y := y0; y < y1; y++ {
					in := y * w
					out := data[y*stride:]
					for x := range w {
						o := x * 6
						bo.PutUint16(out[o:o+2], floatToUint16(rP[in+x]))
						bo.PutUint16(out[o+2:o+4], floatToUint16(gP[in+x]))
						bo.PutUint16(out[o+4:o+6], floatToUint16(bP[in+x]))
					}
				}
			})
			return true
		case PixelRGBA:
			if bo == binary.BigEndian {
				parallelRows(w, h, func(y0, y1 int) {
					if stride == w*8 {
						p0 := y0 * w
						var aPtr *float32
						if aP != nil {
							aPtr = &aP[p0]
						}
						pa := packFloat32RowArgs{r: &rP[p0], g: &gP[p0], b: &bP[p0], a: aPtr, dst: &data[p0*8], n: int64((y1 - y0) * w)}
						packFloat32ToNRGBA64SIMD(&pa)
						return
					}
					for y := y0; y < y1; y++ {
						in := y * w
						var aPtr *float32
						if aP != nil {
							aPtr = &aP[in]
						}
						pa := packFloat32RowArgs{r: &rP[in], g: &gP[in], b: &bP[in], a: aPtr, dst: &data[y*stride], n: int64(w)}
						packFloat32ToNRGBA64SIMD(&pa)
					}
				})
				return true
			}
			parallelRows(w, h, func(y0, y1 int) {
				for y := y0; y < y1; y++ {
					in := y * w
					out := data[y*stride:]
					for x := range w {
						o := x * 8
						av := uint16(65535)
						if aP != nil {
							av = floatToUint16(aP[in+x])
						}
						bo.PutUint16(out[o:o+2], floatToUint16(rP[in+x]))
						bo.PutUint16(out[o+2:o+4], floatToUint16(gP[in+x]))
						bo.PutUint16(out[o+4:o+6], floatToUint16(bP[in+x]))
						bo.PutUint16(out[o+6:o+8], av)
					}
				}
			})
			return true
		case PixelBGRA:
			if bo == binary.BigEndian {
				parallelRows(w, h, func(y0, y1 int) {
					if stride == w*8 {
						p0 := y0 * w
						var aPtr *float32
						if aP != nil {
							aPtr = &aP[p0]
						}
						pa := packFloat32RowArgs{r: &bP[p0], g: &gP[p0], b: &rP[p0], a: aPtr, dst: &data[p0*8], n: int64((y1 - y0) * w)}
						packFloat32ToNRGBA64SIMD(&pa)
						return
					}
					for y := y0; y < y1; y++ {
						in := y * w
						var aPtr *float32
						if aP != nil {
							aPtr = &aP[in]
						}
						pa := packFloat32RowArgs{r: &bP[in], g: &gP[in], b: &rP[in], a: aPtr, dst: &data[y*stride], n: int64(w)}
						packFloat32ToNRGBA64SIMD(&pa)
					}
				})
				return true
			}
			parallelRows(w, h, func(y0, y1 int) {
				for y := y0; y < y1; y++ {
					in := y * w
					out := data[y*stride:]
					for x := range w {
						o := x * 8
						av := uint16(65535)
						if aP != nil {
							av = floatToUint16(aP[in+x])
						}
						bo.PutUint16(out[o:o+2], floatToUint16(bP[in+x]))
						bo.PutUint16(out[o+2:o+4], floatToUint16(gP[in+x]))
						bo.PutUint16(out[o+4:o+6], floatToUint16(rP[in+x]))
						bo.PutUint16(out[o+6:o+8], av)
					}
				}
			})
			return true
		case PixelGray:
			parallelRows(w, h, func(y0, y1 int) {
				for y := y0; y < y1; y++ {
					in := y * w
					out := data[y*stride:]
					for x := range w {
						bo.PutUint16(out[x*2:x*2+2], floatToUint16(rP[in+x]))
					}
				}
			})
			return true
		}
	case SampleFloat32:
		switch layout {
		case PixelRGB:
			parallelRows(w, h, func(y0, y1 int) {
				for y := y0; y < y1; y++ {
					in := y * w
					out := data[y*stride:]
					for x := range w {
						o := x * 12
						bo.PutUint32(out[o:o+4], math.Float32bits(rP[in+x]))
						bo.PutUint32(out[o+4:o+8], math.Float32bits(gP[in+x]))
						bo.PutUint32(out[o+8:o+12], math.Float32bits(bP[in+x]))
					}
				}
			})
			return true
		case PixelRGBA:
			parallelRows(w, h, func(y0, y1 int) {
				for y := y0; y < y1; y++ {
					in := y * w
					out := data[y*stride:]
					const oneBits = uint32(0x3f800000)
					for x := range w {
						o := x * 16
						av := oneBits
						if aP != nil {
							av = math.Float32bits(aP[in+x])
						}
						bo.PutUint32(out[o:o+4], math.Float32bits(rP[in+x]))
						bo.PutUint32(out[o+4:o+8], math.Float32bits(gP[in+x]))
						bo.PutUint32(out[o+8:o+12], math.Float32bits(bP[in+x]))
						bo.PutUint32(out[o+12:o+16], av)
					}
				}
			})
			return true
		case PixelGray:
			parallelRows(w, h, func(y0, y1 int) {
				for y := y0; y < y1; y++ {
					in := y * w
					out := data[y*stride:]
					for x := range w {
						bo.PutUint32(out[x*4:x*4+4], math.Float32bits(rP[in+x]))
					}
				}
			})
			return true
		}
	}
	return false
}

// RasterFromBuffer 将交错像素缓冲区转换为高精度多平面Raster
// 入参: src 源交错像素缓冲
// 返回: *Raster 转换得到的高精度光栅, error 缓冲参数无效或数据不足时返回错误
func RasterFromBuffer(src *PixelBuffer) (*Raster, error) {
	if src == nil || src.Width <= 0 || src.Height <= 0 {
		return nil, formatErr("raster", "invalid pixel buffer")
	}
	bpp := src.Format.BytesPerPixel()
	if bpp == 0 {
		return nil, formatErr("raster", "unsupported pixel format")
	}
	hiR, rowBytesU := bits.Mul(uint(src.Width), uint(bpp))
	maxIntU := uint(int(^uint(0) >> 1))
	if hiR != 0 || rowBytesU > maxIntU {
		return nil, formatErr("raster", "pixel buffer row bytes overflow")
	}
	rowBytes := int(rowBytesU)
	stride := src.Stride
	if stride == 0 {
		stride = rowBytes
	}
	if stride < rowBytes {
		return nil, formatErr("raster", "pixel buffer stride smaller than row bytes")
	}
	hi, prefixBytes := bits.Mul(uint(stride), uint(src.Height-1))
	minBytes, carry := bits.Add(prefixBytes, rowBytesU, 0)
	if hi != 0 || carry != 0 || minBytes > uint(len(src.Data)) {
		return nil, formatErr("raster", "pixel buffer data truncated")
	}
	bo := src.Format.ByteOrder
	if bo == nil {
		bo = binary.LittleEndian
	}
	var bd BitDepth
	switch src.Format.SampleType {
	case SampleUint8:
		bd = BitDepth{BitsPerSample: 8}
	case SampleUint16:
		bd = BitDepth{BitsPerSample: 16}
	case SampleFloat16:
		bd = BitDepth{FloatSample: true, BitsPerSample: 16, ExpBits: 5}
	case SampleFloat32:
		bd = BitDepth{FloatSample: true, BitsPerSample: 32, ExpBits: 8}
	}
	colorCh := 3
	var extra []ExtraChannelInfo
	switch src.Format.Layout {
	case PixelGray:
		colorCh = 1
	case PixelGrayAlpha:
		colorCh = 1
		extra = []ExtraChannelInfo{{Type: ExtraChannelAlpha, BitDepth: bd, AlphaAssociated: src.Format.Premultiplied}}
	case PixelRGBA, PixelBGRA, PixelARGB, PixelABGR:
		extra = []ExtraChannelInfo{{Type: ExtraChannelAlpha, BitDepth: bd, AlphaAssociated: src.Format.Premultiplied}}
	case PixelCMYK:
		extra = []ExtraChannelInfo{{Type: ExtraChannelBlack, BitDepth: bd}}
	case PixelCMYKA:
		extra = []ExtraChannelInfo{
			{Type: ExtraChannelBlack, BitDepth: bd},
			{Type: ExtraChannelAlpha, BitDepth: bd, AlphaAssociated: src.Format.Premultiplied},
		}
	}
	r, err := NewRaster(src.Width, src.Height, colorCh, extra)
	if err != nil {
		return nil, err
	}
	r.BitDepth = bd
	if src.ColorEncoding != nil {
		if colorCh == 3 && src.ColorEncoding.ColorSpace == ColorSpaceGray {
			return nil, formatErr("raster", "3-channel pixel layout conflicts with grayscale color encoding")
		}
		if colorCh == 1 && !src.ColorEncoding.WantICC && src.ColorEncoding.ColorSpace != ColorSpaceGray && src.ColorEncoding.ColorSpace != ColorSpaceRGB {
			return nil, formatErr("raster", "1-channel pixel layout conflicts with non-grayscale color encoding")
		}
		r.ColorEncoding = *src.ColorEncoding
	}
	if colorCh == 1 {
		r.ColorEncoding.ColorSpace = ColorSpaceGray
	}
	if len(src.ICCProfile) > 0 {
		r.ICCProfile = append([]byte(nil), src.ICCProfile...)
		r.ColorEncoding.WantICC = true
	}
	nPix := src.Width * src.Height
	isInt := !bd.FloatSample
	if isInt {
		r.IntPlanes = make([][]int32, len(r.Planes))
		for c := range r.Planes {
			r.IntPlanes[c] = make([]int32, nPix)
		}
	}
	readSample := func(buf []byte) (float32, int32, int) {
		switch src.Format.SampleType {
		case SampleUint8:
			v := buf[0]
			return float32(v) / 255.0, int32(v), 1
		case SampleUint16:
			v := bo.Uint16(buf[:2])
			return float32(v) / 65535.0, int32(v), 2
		case SampleFloat16:
			return f16ToF32(bo.Uint16(buf[:2])), 0, 2
		default:
			return math.Float32frombits(bo.Uint32(buf[:4])), 0, 4
		}
	}
	maxInt := int32(255)
	if src.Format.SampleType == SampleUint16 {
		maxInt = 65535
	}
	for y := range src.Height {
		rowIn := y * stride
		rowOut := y * src.Width
		for x := range src.Width {
			off := rowIn + x*bpp
			idx := rowOut + x
			switch src.Format.Layout {
			case PixelGray:
				fv, iv, _ := readSample(src.Data[off:])
				r.Planes[0][idx] = fv
				if isInt {
					r.IntPlanes[0][idx] = iv
				}
			case PixelGrayAlpha:
				fv, iv, n := readSample(src.Data[off:])
				af, ai, _ := readSample(src.Data[off+n:])
				r.Planes[0][idx], r.Planes[1][idx] = fv, af
				if isInt {
					r.IntPlanes[0][idx], r.IntPlanes[1][idx] = iv, ai
				}
			case PixelRGB:
				rf, ri, n0 := readSample(src.Data[off:])
				gf, gi, n1 := readSample(src.Data[off+n0:])
				bf, bi, _ := readSample(src.Data[off+n0+n1:])
				r.Planes[0][idx], r.Planes[1][idx], r.Planes[2][idx] = rf, gf, bf
				if isInt {
					r.IntPlanes[0][idx], r.IntPlanes[1][idx], r.IntPlanes[2][idx] = ri, gi, bi
				}
			case PixelRGBA:
				rf, ri, n0 := readSample(src.Data[off:])
				gf, gi, n1 := readSample(src.Data[off+n0:])
				bf, bi, n2 := readSample(src.Data[off+n0+n1:])
				af, ai, _ := readSample(src.Data[off+n0+n1+n2:])
				r.Planes[0][idx], r.Planes[1][idx], r.Planes[2][idx], r.Planes[3][idx] = rf, gf, bf, af
				if isInt {
					r.IntPlanes[0][idx], r.IntPlanes[1][idx], r.IntPlanes[2][idx], r.IntPlanes[3][idx] = ri, gi, bi, ai
				}
			case PixelBGR:
				bf, bi, n0 := readSample(src.Data[off:])
				gf, gi, n1 := readSample(src.Data[off+n0:])
				rf, ri, _ := readSample(src.Data[off+n0+n1:])
				r.Planes[0][idx], r.Planes[1][idx], r.Planes[2][idx] = rf, gf, bf
				if isInt {
					r.IntPlanes[0][idx], r.IntPlanes[1][idx], r.IntPlanes[2][idx] = ri, gi, bi
				}
			case PixelBGRA:
				bf, bi, n0 := readSample(src.Data[off:])
				gf, gi, n1 := readSample(src.Data[off+n0:])
				rf, ri, n2 := readSample(src.Data[off+n0+n1:])
				af, ai, _ := readSample(src.Data[off+n0+n1+n2:])
				r.Planes[0][idx], r.Planes[1][idx], r.Planes[2][idx], r.Planes[3][idx] = rf, gf, bf, af
				if isInt {
					r.IntPlanes[0][idx], r.IntPlanes[1][idx], r.IntPlanes[2][idx], r.IntPlanes[3][idx] = ri, gi, bi, ai
				}
			case PixelARGB:
				af, ai, n0 := readSample(src.Data[off:])
				rf, ri, n1 := readSample(src.Data[off+n0:])
				gf, gi, n2 := readSample(src.Data[off+n0+n1:])
				bf, bi, _ := readSample(src.Data[off+n0+n1+n2:])
				r.Planes[0][idx], r.Planes[1][idx], r.Planes[2][idx], r.Planes[3][idx] = rf, gf, bf, af
				if isInt {
					r.IntPlanes[0][idx], r.IntPlanes[1][idx], r.IntPlanes[2][idx], r.IntPlanes[3][idx] = ri, gi, bi, ai
				}
			case PixelABGR:
				af, ai, n0 := readSample(src.Data[off:])
				bf, bi, n1 := readSample(src.Data[off+n0:])
				gf, gi, n2 := readSample(src.Data[off+n0+n1:])
				rf, ri, _ := readSample(src.Data[off+n0+n1+n2:])
				r.Planes[0][idx], r.Planes[1][idx], r.Planes[2][idx], r.Planes[3][idx] = rf, gf, bf, af
				if isInt {
					r.IntPlanes[0][idx], r.IntPlanes[1][idx], r.IntPlanes[2][idx], r.IntPlanes[3][idx] = ri, gi, bi, ai
				}
			case PixelRGBX:
				rf, ri, n0 := readSample(src.Data[off:])
				gf, gi, n1 := readSample(src.Data[off+n0:])
				bf, bi, _ := readSample(src.Data[off+n0+n1:])
				r.Planes[0][idx], r.Planes[1][idx], r.Planes[2][idx] = rf, gf, bf
				if isInt {
					r.IntPlanes[0][idx], r.IntPlanes[1][idx], r.IntPlanes[2][idx] = ri, gi, bi
				}
			case PixelBGRX:
				bf, bi, n0 := readSample(src.Data[off:])
				gf, gi, n1 := readSample(src.Data[off+n0:])
				rf, ri, _ := readSample(src.Data[off+n0+n1:])
				r.Planes[0][idx], r.Planes[1][idx], r.Planes[2][idx] = rf, gf, bf
				if isInt {
					r.IntPlanes[0][idx], r.IntPlanes[1][idx], r.IntPlanes[2][idx] = ri, gi, bi
				}
			case PixelCMYK:
				cf, ci, n0 := readSample(src.Data[off:])
				mf, mi, n1 := readSample(src.Data[off+n0:])
				yf, yi, n2 := readSample(src.Data[off+n0+n1:])
				kf, ki, _ := readSample(src.Data[off+n0+n1+n2:])
				r.Planes[0][idx], r.Planes[1][idx], r.Planes[2][idx], r.Planes[3][idx] = 1.0-cf, 1.0-mf, 1.0-yf, 1.0-kf
				if isInt {
					r.IntPlanes[0][idx], r.IntPlanes[1][idx], r.IntPlanes[2][idx], r.IntPlanes[3][idx] = maxInt-ci, maxInt-mi, maxInt-yi, maxInt-ki
				}
			case PixelCMYKA:
				cf, ci, n0 := readSample(src.Data[off:])
				mf, mi, n1 := readSample(src.Data[off+n0:])
				yf, yi, n2 := readSample(src.Data[off+n0+n1:])
				kf, ki, n3 := readSample(src.Data[off+n0+n1+n2:])
				af, ai, _ := readSample(src.Data[off+n0+n1+n2+n3:])
				if src.Format.Premultiplied {
					afClamped := float32(clamp01(float64(af)))
					r.Planes[0][idx] = max(float32(0), afClamped-cf)
					r.Planes[1][idx] = max(float32(0), afClamped-mf)
					r.Planes[2][idx] = max(float32(0), afClamped-yf)
					r.Planes[3][idx] = max(float32(0), afClamped-kf)
					r.Planes[4][idx] = af
					if isInt {
						r.IntPlanes[0][idx] = max(int32(0), ai-ci)
						r.IntPlanes[1][idx] = max(int32(0), ai-mi)
						r.IntPlanes[2][idx] = max(int32(0), ai-yi)
						r.IntPlanes[3][idx] = max(int32(0), ai-ki)
						r.IntPlanes[4][idx] = ai
					}
				} else {
					r.Planes[0][idx], r.Planes[1][idx], r.Planes[2][idx], r.Planes[3][idx], r.Planes[4][idx] = 1.0-cf, 1.0-mf, 1.0-yf, 1.0-kf, af
					if isInt {
						r.IntPlanes[0][idx], r.IntPlanes[1][idx], r.IntPlanes[2][idx], r.IntPlanes[3][idx], r.IntPlanes[4][idx] = maxInt-ci, maxInt-mi, maxInt-yi, maxInt-ki, ai
					}
				}
			}
		}
	}
	return r, nil
}

// buildU8Inv255F32 预计算0至255除以255.0的单精度浮点查找表
// 返回: [256]float32 归一化查找表
func buildU8Inv255F32() [256]float32 {
	var t [256]float32
	for i := range 256 {
		t[i] = float32(i) * (1.0 / 255.0)
	}
	return t
}

// unpackRGBA8FloatRows 按行带并行将8位交织RGBA或NRGBA字节缓冲查表解包至单精度浮点平面
// 入参: w 宽度, h 高度, bounds 裁剪边界, rect 源矩形, stride 源行步长, pix 源字节缓冲, planes 目标单精度平面切片, hasAlpha 是否解包Alpha通道, workers 并发工作数
func unpackRGBA8FloatRows(w, h int, bounds, rect image.Rectangle, stride int, pix []byte, planes [][]float32, hasAlpha bool, workers int) {
	p0, p1, p2 := planes[0], planes[1], planes[2]
	var p3 []float32
	if hasAlpha {
		p3 = planes[3]
	}
	yOff := bounds.Min.Y - rect.Min.Y
	xOff := (bounds.Min.X - rect.Min.X) * 4
	lut := &u8Inv255F32
	runRange := func(y0, y1 int) {
		if hasAlpha {
			for y := y0; y < y1; y++ {
				srcOff := (y+yOff)*stride + xOff
				dstOff := y * w
				for x := range w {
					o := srcOff + x*4
					p0[dstOff+x] = lut[pix[o]]
					p1[dstOff+x] = lut[pix[o+1]]
					p2[dstOff+x] = lut[pix[o+2]]
					p3[dstOff+x] = lut[pix[o+3]]
				}
			}
			return
		}
		for y := y0; y < y1; y++ {
			srcOff := (y+yOff)*stride + xOff
			dstOff := y * w
			for x := range w {
				o := srcOff + x*4
				p0[dstOff+x] = lut[pix[o]]
				p1[dstOff+x] = lut[pix[o+1]]
				p2[dstOff+x] = lut[pix[o+2]]
			}
		}
	}
	nw := normalizeWorkers(workers)
	if nw <= 1 || w*h < 65536 {
		runRange(0, h)
		return
	}
	if maxW := h / 16; nw > maxW {
		nw = max(1, maxW)
	}
	runWorkerSlots(nw, func(i int) {
		runRange(i*h/nw, (i+1)*h/nw)
	})
}

// rasterFromImagePooled 为EncodeContext临时编码路径构建光栅并在8位RGBA或NRGBA浮点路径下复用对象池平面
// 入参: m 标准库图像, wantFloat 是否需要浮点平面, wantInt 是否需要整型平面, workers 并发工作数
// 返回: *Raster 构建完成的光栅对象, []*float32Buf 需在编码完成后归还的池化浮点缓冲列表, error 校验错误
func rasterFromImagePooled(m image.Image, wantFloat, wantInt bool, workers int) (*Raster, []*float32Buf, error) {
	if wantFloat && !wantInt && m != nil {
		bounds := m.Bounds()
		w, h := bounds.Dx(), bounds.Dy()
		if w > 0 && h > 0 {
			var rect image.Rectangle
			var stride int
			var pix []byte
			var isPremul bool
			matched := false
			switch img := m.(type) {
			case *image.NRGBA:
				rect, stride, pix, isPremul, matched = img.Rect, img.Stride, img.Pix, false, true
			case *image.RGBA:
				rect, stride, pix, isPremul, matched = img.Rect, img.Stride, img.Pix, true, true
			}
			if matched {
				hi, nPixU := bits.Mul(uint(w), uint(h))
				if hi != 0 || nPixU > uint(int(^uint(0)>>1)) {
					return nil, nil, formatErr("raster", "image pixel count overflow")
				}
				if err := checkPixBounds(w, h, 4, bounds, rect, stride, len(pix)); err != nil {
					return nil, nil, err
				}
				hasAlpha := false
				yOff := bounds.Min.Y - rect.Min.Y
				xOff := (bounds.Min.X - rect.Min.X) * 4
				for y := range h {
					srcOff := (y+yOff)*stride + xOff
					for x := range w {
						if pix[srcOff+x*4+3] != 255 {
							hasAlpha = true
							break
						}
					}
					if hasAlpha {
						break
					}
				}
				nPix := int(nPixU)
				ch := 3
				var extra []ExtraChannelInfo
				if hasAlpha {
					ch = 4
					extra = []ExtraChannelInfo{{
						Type:            ExtraChannelAlpha,
						BitDepth:        BitDepth{BitsPerSample: 8},
						AlphaAssociated: isPremul,
					}}
				}
				poolBufs := make([]*float32Buf, ch)
				planes := make([][]float32, ch)
				for i := range ch {
					poolBufs[i] = getFilterBuf(nPix)
					planes[i] = poolBufs[i].data
				}
				unpackRGBA8FloatRows(w, h, bounds, rect, stride, pix, planes, hasAlpha, workers)
				return &Raster{
					Width:         w,
					Height:        h,
					ColorChannels: 3,
					BitDepth:      BitDepth{BitsPerSample: 8},
					ColorEncoding: defaultColorEncoding(false),
					ExtraChannels: extra,
					Planes:        planes,
				}, poolBufs, nil
			}
		}
	}
	r, err := rasterFromImageMode(m, wantFloat, wantInt)
	return r, nil, err
}

// rasterFromRGBA8 从8位交织RGBA或NRGBA字节缓冲按需单套平面构建高精度Raster
// 入参: w 裁剪宽度, h 裁剪高度, bounds 目标边界, rect 源缓冲矩形, stride 源行步长, pix 源字节缓冲, hasAlpha 是否保留Alpha通道, premul 是否为预乘Alpha, wantFloat 是否分配浮点平面, wantInt 是否分配整型平面
// 返回: *Raster 构建完成的光栅对象
func rasterFromRGBA8(w, h int, bounds, rect image.Rectangle, stride int, pix []byte, hasAlpha, premul, wantFloat, wantInt bool) *Raster {
	nPix := w * h
	ch := 3
	var extra []ExtraChannelInfo
	if hasAlpha {
		ch = 4
		extra = []ExtraChannelInfo{{
			Type:            ExtraChannelAlpha,
			BitDepth:        BitDepth{BitsPerSample: 8},
			AlphaAssociated: premul,
		}}
	}
	var planes [][]float32
	var intPlanes [][]int32
	if wantFloat {
		planes = make([][]float32, ch)
		for i := range ch {
			planes[i] = make([]float32, nPix)
		}
	}
	if wantInt {
		intPlanes = make([][]int32, ch)
		for i := range ch {
			intPlanes[i] = make([]int32, nPix)
		}
	}
	const inv255 = 1.0 / 255.0
	if wantFloat && !wantInt {
		p0, p1, p2 := planes[0], planes[1], planes[2]
		var p3 []float32
		if hasAlpha {
			p3 = planes[3]
		}
		for y := range h {
			srcOff := (y+bounds.Min.Y-rect.Min.Y)*stride + (bounds.Min.X-rect.Min.X)*4
			dstOff := y * w
			if hasAlpha {
				for x := range w {
					o := srcOff + x*4
					p0[dstOff+x] = float32(pix[o]) * inv255
					p1[dstOff+x] = float32(pix[o+1]) * inv255
					p2[dstOff+x] = float32(pix[o+2]) * inv255
					p3[dstOff+x] = float32(pix[o+3]) * inv255
				}
			} else {
				for x := range w {
					o := srcOff + x*4
					p0[dstOff+x] = float32(pix[o]) * inv255
					p1[dstOff+x] = float32(pix[o+1]) * inv255
					p2[dstOff+x] = float32(pix[o+2]) * inv255
				}
			}
		}
	} else if !wantFloat && wantInt {
		i0, i1, i2 := intPlanes[0], intPlanes[1], intPlanes[2]
		var i3 []int32
		if hasAlpha {
			i3 = intPlanes[3]
		}
		for y := range h {
			srcOff := (y+bounds.Min.Y-rect.Min.Y)*stride + (bounds.Min.X-rect.Min.X)*4
			dstOff := y * w
			if hasAlpha {
				for x := range w {
					o := srcOff + x*4
					i0[dstOff+x] = int32(pix[o])
					i1[dstOff+x] = int32(pix[o+1])
					i2[dstOff+x] = int32(pix[o+2])
					i3[dstOff+x] = int32(pix[o+3])
				}
			} else {
				for x := range w {
					o := srcOff + x*4
					i0[dstOff+x] = int32(pix[o])
					i1[dstOff+x] = int32(pix[o+1])
					i2[dstOff+x] = int32(pix[o+2])
				}
			}
		}
	} else {
		for y := range h {
			srcOff := (y+bounds.Min.Y-rect.Min.Y)*stride + (bounds.Min.X-rect.Min.X)*4
			dstOff := y * w
			for x := range w {
				o := srcOff + x*4
				r := pix[o]
				g := pix[o+1]
				b := pix[o+2]
				intPlanes[0][dstOff+x] = int32(r)
				intPlanes[1][dstOff+x] = int32(g)
				intPlanes[2][dstOff+x] = int32(b)
				planes[0][dstOff+x] = float32(r) * inv255
				planes[1][dstOff+x] = float32(g) * inv255
				planes[2][dstOff+x] = float32(b) * inv255
				if hasAlpha {
					a := pix[o+3]
					intPlanes[3][dstOff+x] = int32(a)
					planes[3][dstOff+x] = float32(a) * inv255
				}
			}
		}
	}
	return &Raster{
		Width:         w,
		Height:        h,
		ColorChannels: 3,
		BitDepth:      BitDepth{BitsPerSample: 8},
		ColorEncoding: defaultColorEncoding(false),
		ExtraChannels: extra,
		Planes:        planes,
		IntPlanes:     intPlanes,
	}
}

// rasterFromRGBA16 从16位大端交织RGBA64或NRGBA64字节缓冲按需单套平面构建高精度Raster
// 入参: w 裁剪宽度, h 裁剪高度, bounds 目标边界, rect 源缓冲矩形, stride 源行步长, pix 源字节缓冲, hasAlpha 是否保留Alpha通道, premul 是否为预乘Alpha, wantFloat 是否分配浮点平面, wantInt 是否分配整型平面
// 返回: *Raster 构建完成的光栅对象
func rasterFromRGBA16(w, h int, bounds, rect image.Rectangle, stride int, pix []byte, hasAlpha, premul, wantFloat, wantInt bool) *Raster {
	nPix := w * h
	ch := 3
	var extra []ExtraChannelInfo
	if hasAlpha {
		ch = 4
		extra = []ExtraChannelInfo{{
			Type:            ExtraChannelAlpha,
			BitDepth:        BitDepth{BitsPerSample: 16},
			AlphaAssociated: premul,
		}}
	}
	var planes [][]float32
	var intPlanes [][]int32
	if wantFloat {
		planes = make([][]float32, ch)
		for i := range ch {
			planes[i] = make([]float32, nPix)
		}
	}
	if wantInt {
		intPlanes = make([][]int32, ch)
		for i := range ch {
			intPlanes[i] = make([]int32, nPix)
		}
	}
	const inv65535 = 1.0 / 65535.0
	if wantFloat && !wantInt {
		p0, p1, p2 := planes[0], planes[1], planes[2]
		var p3 []float32
		if hasAlpha {
			p3 = planes[3]
		}
		for y := range h {
			srcOff := (y+bounds.Min.Y-rect.Min.Y)*stride + (bounds.Min.X-rect.Min.X)*8
			dstOff := y * w
			for x := range w {
				o := srcOff + x*8
				r := uint16(pix[o])<<8 | uint16(pix[o+1])
				g := uint16(pix[o+2])<<8 | uint16(pix[o+3])
				b := uint16(pix[o+4])<<8 | uint16(pix[o+5])
				p0[dstOff+x] = float32(r) * inv65535
				p1[dstOff+x] = float32(g) * inv65535
				p2[dstOff+x] = float32(b) * inv65535
				if hasAlpha {
					a := uint16(pix[o+6])<<8 | uint16(pix[o+7])
					p3[dstOff+x] = float32(a) * inv65535
				}
			}
		}
	} else if !wantFloat && wantInt {
		i0, i1, i2 := intPlanes[0], intPlanes[1], intPlanes[2]
		var i3 []int32
		if hasAlpha {
			i3 = intPlanes[3]
		}
		for y := range h {
			srcOff := (y+bounds.Min.Y-rect.Min.Y)*stride + (bounds.Min.X-rect.Min.X)*8
			dstOff := y * w
			for x := range w {
				o := srcOff + x*8
				r := uint16(pix[o])<<8 | uint16(pix[o+1])
				g := uint16(pix[o+2])<<8 | uint16(pix[o+3])
				b := uint16(pix[o+4])<<8 | uint16(pix[o+5])
				i0[dstOff+x] = int32(r)
				i1[dstOff+x] = int32(g)
				i2[dstOff+x] = int32(b)
				if hasAlpha {
					a := uint16(pix[o+6])<<8 | uint16(pix[o+7])
					i3[dstOff+x] = int32(a)
				}
			}
		}
	} else {
		for y := range h {
			srcOff := (y+bounds.Min.Y-rect.Min.Y)*stride + (bounds.Min.X-rect.Min.X)*8
			dstOff := y * w
			for x := range w {
				o := srcOff + x*8
				r := uint16(pix[o])<<8 | uint16(pix[o+1])
				g := uint16(pix[o+2])<<8 | uint16(pix[o+3])
				b := uint16(pix[o+4])<<8 | uint16(pix[o+5])
				intPlanes[0][dstOff+x] = int32(r)
				intPlanes[1][dstOff+x] = int32(g)
				intPlanes[2][dstOff+x] = int32(b)
				planes[0][dstOff+x] = float32(r) * inv65535
				planes[1][dstOff+x] = float32(g) * inv65535
				planes[2][dstOff+x] = float32(b) * inv65535
				if hasAlpha {
					a := uint16(pix[o+6])<<8 | uint16(pix[o+7])
					intPlanes[3][dstOff+x] = int32(a)
					planes[3][dstOff+x] = float32(a) * inv65535
				}
			}
		}
	}
	return &Raster{
		Width:         w,
		Height:        h,
		ColorChannels: 3,
		BitDepth:      BitDepth{BitsPerSample: 16},
		ColorEncoding: defaultColorEncoding(false),
		ExtraChannels: extra,
		Planes:        planes,
		IntPlanes:     intPlanes,
	}
}

// floatToUint8 将单位区间浮点样本裁剪并四舍五入量化为8位无符号整数
// 入参: v 浮点样本值
// 返回: uint8 量化后的8位像素值
func floatToUint8(v float32) uint8 {
	fv := float64(v)
	if !(fv > 0) {
		return 0
	}
	if fv >= 1 {
		return 255
	}
	return uint8(fv*255.0 + 0.5)
}

// floatToUint16 将单位区间浮点样本裁剪并四舍五入量化为16位无符号整数
// 入参: v 浮点样本值
// 返回: uint16 量化后的16位像素值
func floatToUint16(v float32) uint16 {
	fv := float64(v)
	if !(fv > 0) {
		return 0
	}
	if fv >= 1 {
		return 65535
	}
	return uint16(fv*65535.0 + 0.5)
}

// convertModularSignedIntRangeToFloat 将有符号整数样本区间按位深倒数缩放转换为单精度浮点
// 入参: dst 目标单精度切片, src 源有符号整数切片, bd 样本位深描述
func convertModularSignedIntRangeToFloat(dst []float32, src []int32, bd BitDepth) {
	n := len(dst)
	if n == 0 {
		return
	}
	if bd.BitsPerSample == 0 || bd.BitsPerSample > 32 {
		clear(dst)
		return
	}
	invDenom := 1.0 / float64((uint64(1)<<bd.BitsPerSample)-1)
	for i, v := range src[:n] {
		dst[i] = float32(float64(v) * invDenom)
	}
}

// convertModularIntRangeToFloat 将整数样本区间按外提倒数乘法或浮点位模式批量转换为单精度浮点
// 入参: dst 目标单精度切片, src 源整数切片, bd 样本位深描述
func convertModularIntRangeToFloat(dst []float32, src []int32, bd BitDepth) {
	n := len(dst)
	if n == 0 {
		return
	}
	if !bd.FloatSample {
		if bd.BitsPerSample == 0 || bd.BitsPerSample > 32 {
			clear(dst)
			return
		}
		if bd.BitsPerSample == 32 {
			const inv32 = 1.0 / 4294967295.0
			for i, v := range src[:n] {
				dst[i] = float32(float64(uint32(v)) * inv32)
			}
			return
		}
		invDenom := 1.0 / float64((uint64(1)<<bd.BitsPerSample)-1)
		for i, v := range src[:n] {
			dst[i] = float32(float64(v) * invDenom)
		}
		return
	}
	if bd.BitsPerSample == 32 && bd.ExpBits == 8 {
		for i, v := range src[:n] {
			dst[i] = math.Float32frombits(uint32(v))
		}
		return
	}
	for i, v := range src[:n] {
		dst[i] = modularIntToFloat(v, bd)
	}
}

// convertModularIntPlaneToFloatInto 并行将整幅Modular整数通道平面按位深转换为单精度浮点写入目标切片
// 入参: dst 目标单精度浮点平面, src 源Modular整数平面, bd 样本位深描述
func convertModularIntPlaneToFloatInto(dst []float32, src []int32, bd BitDepth) {
	n := len(dst)
	if n == 0 {
		return
	}
	nw := runtime.GOMAXPROCS(0)
	if nw <= 1 || n < 65536 {
		convertModularIntRangeToFloat(dst, src, bd)
		return
	}
	if maxW := n / 32768; nw > maxW {
		nw = maxW
	}
	runWorkerSlots(nw, func(i int) {
		s := i * n / nw
		e := (i + 1) * n / nw
		convertModularIntRangeToFloat(dst[s:e], src[s:e], bd)
	})
}

// checkPixBounds 校验切片图像的矩形范围、行步长与像素缓冲长度是否足以安全访问全部像素
// 入参: w 裁剪宽度, h 裁剪高度, bpp 每像素字节数, bounds 裁剪边界, rect 源图像矩形, stride 源行步长, pixLen 源像素切片长度
// 返回: error 边界非法或像素切片不足时返回错误
func checkPixBounds(w, h, bpp int, bounds, rect image.Rectangle, stride, pixLen int) error {
	if !bounds.In(rect) || stride < 0 {
		return formatErr("raster", "image bounds or stride out of range")
	}
	dx := uint64(bounds.Min.X - rect.Min.X)
	dy := uint64(bounds.Min.Y - rect.Min.Y)
	hiR, rowBytes := bits.Mul64(uint64(w), uint64(bpp))
	if hiR != 0 || uint64(stride) < rowBytes {
		return formatErr("raster", "image stride smaller than row width")
	}
	lastRow, c0 := bits.Add64(dy, uint64(h-1), 0)
	hiY, yOff := bits.Mul64(lastRow, uint64(stride))
	hiX, xOff := bits.Mul64(dx, uint64(bpp))
	off1, c1 := bits.Add64(yOff, xOff, 0)
	lastEnd, c2 := bits.Add64(off1, rowBytes, 0)
	if c0 != 0 || hiY != 0 || hiX != 0 || c1 != 0 || c2 != 0 || lastEnd > uint64(pixLen) {
		return formatErr("raster", "image pixel buffer truncated")
	}
	return nil
}

// checkYCbCrBounds 校验YCbCr图像的亮度与色度平面缓冲长度是否足以覆盖目标裁剪边界
// 入参: img 源YCbCr图像, bounds 目标裁剪边界
// 返回: error 边界非法或平面缓冲不足时返回错误
func checkYCbCrBounds(img *image.YCbCr, bounds image.Rectangle) error {
	w := bounds.Dx()
	cw := w
	switch img.SubsampleRatio {
	case image.YCbCrSubsampleRatio422, image.YCbCrSubsampleRatio420:
		cw = (bounds.Max.X+1)/2 - bounds.Min.X/2
	case image.YCbCrSubsampleRatio411, image.YCbCrSubsampleRatio410:
		cw = (bounds.Max.X+3)/4 - bounds.Min.X/4
	}
	if !bounds.In(img.Rect) || img.YStride < w || img.CStride < cw {
		return formatErr("raster", "YCbCr bounds or stride out of range")
	}
	minX, minY := bounds.Min.X, bounds.Min.Y
	maxX, maxY := bounds.Max.X-1, bounds.Max.Y-1
	y0 := img.YOffset(minX, minY)
	y1 := img.YOffset(maxX, maxY)
	c0 := img.COffset(minX, minY)
	c1 := img.COffset(maxX, maxY)
	if y0 < 0 || y1 < 0 || y1 >= len(img.Y) || c0 < 0 || c1 < 0 || c1 >= len(img.Cb) || c1 >= len(img.Cr) {
		return formatErr("raster", "YCbCr plane buffer truncated")
	}
	return nil
}

// initPackGrayPrep 在像素循环外预计算RGB转灰度所需的XYB解缩放、Opsin逆矩阵亮度权重及ICC Matrix-TRC参数
// 入参: ce 源色彩编码配置, icc 源ICC配置字节, intensityTarget 峰值亮度（尼特）, wr 红色亮度权重, wg 绿色亮度权重, wb 蓝色亮度权重, oim 可选XYB Opsin逆矩阵
// 返回: packGrayPrep 预计算完成的热路径灰度转换参数
func initPackGrayPrep(ce ColorEncoding, icc []byte, intensityTarget float32, wr, wg, wb float64, oim OpsinInverseMatrix) packGrayPrep {
	p := packGrayPrep{
		wr:              wr,
		wg:              wg,
		wb:              wb,
		intensityTarget: intensityTarget,
	}
	if ce.ColorSpace == ColorSpaceXYB {
		if oim == (OpsinInverseMatrix{}) {
			oim = defaultOpsinInverseMatrix
		}
		it := float64(intensityTarget)
		if it <= 0 {
			it = 255.0
		}
		p.xybScale = 255.0 / it
		for c := range 3 {
			p.xybBias[c] = float64(oim.OpsinBias[c])
			p.xybCB[c] = math.Cbrt(p.xybBias[c])
		}
		const lrW, lgW, lbW = 0.21263900587151036, 0.71516867876775593, 0.07219231536073371
		m := oim.Matrix
		p.xybLW[0] = lrW*float64(m[0]) + lgW*float64(m[3]) + lbW*float64(m[6])
		p.xybLW[1] = lrW*float64(m[1]) + lgW*float64(m[4]) + lbW*float64(m[7])
		p.xybLW[2] = lrW*float64(m[2]) + lgW*float64(m[5]) + lbW*float64(m[8])
	} else if ce.WantICC && len(icc) > 0 {
		if mtrc := parseICCMatrixTRC(icc); mtrc != nil && !mtrc.isGray {
			p.mtrc = mtrc
			const lrW, lgW, lbW = 0.21263900587151036, 0.71516867876775593, 0.07219231536073371
			m := mtrc.iccToSRGB
			p.mtrcLW[0] = lrW*m[0] + lgW*m[3] + lbW*m[6]
			p.mtrcLW[1] = lrW*m[1] + lgW*m[4] + lbW*m[7]
			p.mtrcLW[2] = lrW*m[2] + lgW*m[5] + lbW*m[8]
		} else {
			intent := ce.RenderingIntent
			if len(icc) >= 68 {
				intent = RenderingIntent(binary.BigEndian.Uint32(icc[64:68]) & 3)
			}
			if cicp := parseICCCICPOnly(icc, intent); cicp != nil {
				p.hasCICP = true
				p.cicpCE = *cicp
				p.wr, p.wg, p.wb = hlgLumaWeights(*cicp)
			}
		}
	}
	return p
}

// packRGBToGray 在考虑源色彩传递函数线性化、ICC配置与XYB空间转换下将单像素三通道样本转换为灰度样本
// 入参: rv 第一通道样本值, gv 第二通道样本值, bv 第三通道样本值, ce 源色彩编码配置, prep 循环外预计算的灰度转换参数
// 返回: float32 转换后的灰度样本值
func packRGBToGray(rv, gv, bv float32, ce ColorEncoding, prep *packGrayPrep) float32 {
	if ce.ColorSpace == ColorSpaceXYB {
		xv := float64(rv)*invScaledXYBMulX - scaledXYBOffX
		yv := float64(gv)*invScaledXYBMulY - scaledXYBOffY
		bVal := float64(bv)*invScaledXYBMulB - scaledXYBOffB + yv
		g0 := yv + xv - prep.xybCB[0]
		g1 := yv - xv - prep.xybCB[1]
		g2 := bVal - prep.xybCB[2]
		m0 := g0*g0*g0 + prep.xybBias[0]
		m1 := g1*g1*g1 + prep.xybBias[1]
		m2 := g2*g2*g2 + prep.xybBias[2]
		y := (prep.xybLW[0]*m0 + prep.xybLW[1]*m1 + prep.xybLW[2]*m2) * prep.xybScale
		return float32(linearToSRGB(y))
	}
	if ce.WantICC {
		if prep.mtrc != nil {
			lr := prep.mtrc.trc[0].toLinear(float64(rv))
			lg := prep.mtrc.trc[1].toLinear(float64(gv))
			lb := prep.mtrc.trc[2].toLinear(float64(bv))
			y := prep.mtrcLW[0]*lr + prep.mtrcLW[1]*lg + prep.mtrcLW[2]*lb
			return float32(prep.mtrc.trc[0].fromLinear(y))
		}
		if prep.hasCICP {
			ce = prep.cicpCE
		} else {
			return float32(prep.wr*float64(rv) + prep.wg*float64(gv) + prep.wb*float64(bv))
		}
	}
	if ce.ColorSpace == ColorSpaceUnknown {
		return float32(prep.wr*float64(rv) + prep.wg*float64(gv) + prep.wb*float64(bv))
	}
	wr, wg, wb := prep.wr, prep.wg, prep.wb
	intensityTarget := prep.intensityTarget
	if !ce.HaveGamma {
		switch ce.TransferFunction {
		case TransferSRGB:
			y := wr*srgbToLinear(float64(rv)) + wg*srgbToLinear(float64(gv)) + wb*srgbToLinear(float64(bv))
			return float32(linearToSRGB(y))
		case Transfer709:
			y := wr*bt709ToLinear(float64(rv)) + wg*bt709ToLinear(float64(gv)) + wb*bt709ToLinear(float64(bv))
			return float32(linearTo709(y))
		case TransferDCI:
			toLin := func(v float64) float64 {
				if v < 0 {
					return -math.Pow(-v, 2.6)
				}
				return math.Pow(v, 2.6)
			}
			y := wr*toLin(float64(rv)) + wg*toLin(float64(gv)) + wb*toLin(float64(bv))
			if y < 0 {
				return float32(-math.Pow(-y, 1.0/2.6))
			}
			return float32(math.Pow(y, 1.0/2.6))
		case TransferPQ:
			it := float64(intensityTarget)
			if it <= 0 {
				it = 10000.0
			}
			y := wr*pqToLinear(float64(rv), it) + wg*pqToLinear(float64(gv), it) + wb*pqToLinear(float64(bv), it)
			return float32(linearToPQ(y, it))
		case TransferHLG:
			y := wr*hlgChannelToScene(float64(rv)) + wg*hlgChannelToScene(float64(gv)) + wb*hlgChannelToScene(float64(bv))
			return float32(linearToHLGChannel(y))
		}
	}
	if ce.HaveGamma && ce.Gamma > 0 {
		invG := 1.0 / ce.Gamma
		toLin := func(v float64) float64 {
			if v < 0 {
				return -math.Pow(-v, invG)
			}
			return math.Pow(v, invG)
		}
		y := wr*toLin(float64(rv)) + wg*toLin(float64(gv)) + wb*toLin(float64(bv))
		if y < 0 {
			return float32(-math.Pow(-y, ce.Gamma))
		}
		return float32(math.Pow(y, ce.Gamma))
	}
	return float32(wr*float64(rv) + wg*float64(gv) + wb*float64(bv))
}

// defaultColorEncoding 生成默认D65/sRGB色彩编码配置
// 入参: gray 是否为灰度色彩空间
// 返回: ColorEncoding 默认色彩编码配置
func defaultColorEncoding(gray bool) ColorEncoding {
	cs := ColorSpaceRGB
	if gray {
		cs = ColorSpaceGray
	}
	return ColorEncoding{
		ColorSpace:       cs,
		WhitePoint:       WhitePointD65,
		Primaries:        PrimariesSRGB,
		TransferFunction: TransferSRGB,
		RenderingIntent:  IntentRelative,
	}
}

// Clone 深拷贝整个Raster
// 返回: *Raster 独立的光栅副本（接收者为nil时返回nil）
func (r *Raster) Clone() *Raster {
	if r == nil {
		return nil
	}
	cp := &Raster{
		Width:              r.Width,
		Height:             r.Height,
		ColorChannels:      r.ColorChannels,
		BitDepth:           r.BitDepth,
		ColorEncoding:      r.ColorEncoding,
		ICCProfile:         append([]byte(nil), r.ICCProfile...),
		ToneMapping:        r.ToneMapping,
		OpsinInverseMatrix: r.OpsinInverseMatrix,
		ExtraChannels:      append([]ExtraChannelInfo(nil), r.ExtraChannels...),
	}
	if len(r.Planes) > 0 {
		cp.Planes = make([][]float32, len(r.Planes))
		for i, p := range r.Planes {
			cp.Planes[i] = append([]float32(nil), p...)
		}
	}
	if len(r.IntPlanes) > 0 {
		cp.IntPlanes = make([][]int32, len(r.IntPlanes))
		for i, p := range r.IntPlanes {
			cp.IntPlanes[i] = append([]int32(nil), p...)
		}
	}
	return cp
}

// FloatPlanes 返回光栅的浮点像素平面切片，当仅保存无损IntPlanes时按需并行物化转换而不修改接收者
// 返回: [][]float32 浮点像素平面切片
func (r *Raster) FloatPlanes() [][]float32 {
	if r == nil || r.Width <= 0 || r.Height <= 0 || r.ColorChannels <= 0 {
		return nil
	}
	hi, nPixU := bits.Mul(uint(r.Width), uint(r.Height))
	if hi != 0 || nPixU > uint(int(^uint(0)>>1)) {
		return nil
	}
	return r.floatPlanes(int(nPixU))
}

// Bounds 返回Raster的像素边界矩形，接收者为nil或尺寸无效时返回空矩形
// 返回: image.Rectangle 图像边界矩形
func (r *Raster) Bounds() image.Rectangle {
	if r == nil || r.Width <= 0 || r.Height <= 0 {
		return image.Rectangle{}
	}
	return image.Rect(0, 0, r.Width, r.Height)
}

// AlphaIndex 返回首个Alpha扩展通道在ExtraChannels中的索引，不存在时返回-1
// 返回: int Alpha通道索引，不存在时返回-1
func (r *Raster) AlphaIndex() int {
	if r == nil {
		return -1
	}
	for i, ec := range r.ExtraChannels {
		if ec.Type == ExtraChannelAlpha {
			return i
		}
	}
	return -1
}

// BlackIndex 返回首个Black（CMYK K）扩展通道在ExtraChannels中的索引，不存在时返回-1
// 返回: int Black通道索引，不存在时返回-1
func (r *Raster) BlackIndex() int {
	if r == nil {
		return -1
	}
	for i, ec := range r.ExtraChannels {
		if ec.Type == ExtraChannelBlack {
			return i
		}
	}
	return -1
}

// ConvertColor 对已有Raster执行独立的色彩空间转换、ICC应用、专色合成、HDR色调映射与解预乘Alpha
// 入参: ctx 用于取消控制的Context, opts 可选色彩转换配置（nil时返回深拷贝）
// 返回: *Raster 转换后的高精度光栅副本, error 取消或光栅数据非法时返回错误
func (r *Raster) ConvertColor(ctx context.Context, opts *ColorConvertOptions) (*Raster, error) {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if r == nil || r.Width <= 0 || r.Height <= 0 || (r.ColorChannels != 1 && r.ColorChannels != 3) {
		return nil, formatErr("raster", "invalid raster")
	}
	var o ColorConvertOptions
	if opts != nil {
		o = *opts
	}
	if math.IsNaN(float64(o.DisplayNits)) || math.IsInf(float64(o.DisplayNits), 0) || o.DisplayNits < 0 {
		return nil, formatErr("raster", "invalid DisplayNits")
	}
	hi, nPixU := bits.Mul(uint(r.Width), uint(r.Height))
	if hi != 0 || nPixU > uint(int(^uint(0)>>1)) {
		return nil, formatErr("raster", "raster dimensions overflow")
	}
	nPix := int(nPixU)
	srcPlanes := r.floatPlanes(nPix)
	if len(srcPlanes) < r.ColorChannels {
		return nil, formatErr("raster", "missing raster planes")
	}
	for c := range r.ColorChannels {
		if len(srcPlanes[c]) < nPix {
			return nil, formatErr("raster", "truncated raster planes")
		}
	}
	planeCount := len(srcPlanes)
	workPlanes := make([][]float32, planeCount)
	for i, p := range srcPlanes {
		workPlanes[i] = append([]float32(nil), p...)
	}
	hdr := &codestreamHeader{
		width:         uint32(r.Width),
		height:        uint32(r.Height),
		bitDepth:      r.BitDepth,
		colorEncoding: r.ColorEncoding,
		iccProfile:    r.ICCProfile,
		toneMapping:   r.ToneMapping,
		opsinMatrix:   r.OpsinInverseMatrix,
		extraChannels: r.ExtraChannels,
	}
	if hdr.opsinMatrix == (OpsinInverseMatrix{}) {
		hdr.opsinMatrix = defaultOpsinInverseMatrix
	}
	isLinearSpot := !r.ColorEncoding.WantICC && !r.ColorEncoding.HaveGamma && r.ColorEncoding.TransferFunction == TransferLinear
	if o.RenderSpotColor {
		renderSpotColors(workPlanes, hdr, isLinearSpot)
	}
	decOpts := DecodeOptions{
		OutputColorEncoding: o.OutputColorEncoding,
		OutputICCProfile:    o.OutputICCProfile,
		DisplayNits:         o.DisplayNits,
		CMS:                 o.CMS,
		UnpremultiplyAlpha:  o.UnpremultiplyAlpha,
	}
	outPlanes, outCE, outICC, outColorCh, outExtra, _, err := finalizeColorAndPremul(ctx, workPlanes, nil, hdr, decOpts, false)
	if err != nil {
		return nil, err
	}
	outTM := r.ToneMapping
	if o.DisplayNits > 0 && (outTM.IntensityTarget <= 0 || o.DisplayNits < outTM.IntensityTarget) {
		outTM.IntensityTarget = o.DisplayNits
	}
	return &Raster{
		Width:              r.Width,
		Height:             r.Height,
		ColorChannels:      outColorCh,
		BitDepth:           r.BitDepth,
		ColorEncoding:      outCE,
		ICCProfile:         outICC,
		ToneMapping:        outTM,
		OpsinInverseMatrix: hdr.opsinMatrix,
		ExtraChannels:      outExtra,
		Planes:             outPlanes,
	}, nil
}

// Display 在Context控制下将原生Raster转换为标准库image.Image显示图像，可选应用内嵌ICC、广色域转换与HDR色调映射
// 入参: ctx 用于取消控制的Context, opts 可选显示转换配置（nil时按当前光栅直接量化）
// 返回: image.Image 渲染后的标准库图像, error 取消或光栅非法时返回错误
func (r *Raster) Display(ctx context.Context, opts *DisplayOptions) (image.Image, error) {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if r == nil || r.Width <= 0 || r.Height <= 0 || (len(r.Planes) == 0 && len(r.IntPlanes) == 0) {
		return nil, formatErr("raster", "invalid raster")
	}
	var o DisplayOptions
	if opts != nil {
		o = *opts
	}
	if math.IsNaN(float64(o.DisplayNits)) || math.IsInf(float64(o.DisplayNits), 0) || o.DisplayNits < 0 {
		return nil, formatErr("raster", "invalid DisplayNits")
	}
	hi, nPixU := bits.Mul(uint(r.Width), uint(r.Height))
	if hi != 0 || nPixU > uint(int(^uint(0)>>1)) {
		return nil, formatErr("raster", "raster dimensions overflow")
	}
	dstCE := o.OutputColorEncoding
	if o.ApplyICC && dstCE == nil && len(o.OutputICCProfile) == 0 {
		if r.ColorChannels == 1 && r.BlackIndex() < 0 {
			g := ColorEncodingGraySRGB()
			dstCE = &g
		} else {
			s := ColorEncodingSRGB()
			dstCE = &s
		}
	}
	needConvert := dstCE != nil || len(o.OutputICCProfile) > 0 || o.DisplayNits > 0 || o.RenderSpotColor || o.UnpremultiplyAlpha || o.CMS != nil
	if !needConvert {
		return r.Image(), nil
	}
	if o.CMS == nil && len(o.OutputICCProfile) == 0 && !o.RenderSpotColor && o.DisplayNits == 0 && r.BlackIndex() < 0 && (r.ColorChannels == 1 || r.ColorChannels == 3) && r.ToneMapping.IntensityTarget <= 255.0 {
		targetCE := r.ColorEncoding
		if dstCE != nil {
			targetCE = *dstCE
			targetCE.WantICC = false
		}
		if targetCE.ColorSpace == ColorSpaceRGB || targetCE.ColorSpace == ColorSpaceGray {
			if targetCE.WhitePoint == 0 {
				targetCE.WhitePoint = WhitePointD65
			}
			if targetCE.ColorSpace == ColorSpaceRGB && targetCE.Primaries == 0 {
				targetCE.Primaries = PrimariesSRGB
			}
			if !targetCE.HaveGamma && targetCE.TransferFunction == 0 {
				targetCE.TransferFunction = TransferSRGB
			}
		}
		if isStdSRGBEncoding(targetCE, TransferSRGB) && !r.ColorEncoding.WantICC {
			var srcMode uint8
			canFuse := false
			if r.ColorEncoding.ColorSpace == ColorSpaceXYB && r.ColorChannels == 3 {
				srcMode = fusedSrcXYBScaled
				canFuse = true
			} else if isStdSRGBEncoding(r.ColorEncoding, TransferLinear) {
				srcMode = fusedSrcLinearSRGB
				canFuse = true
			} else if isStdSRGBEncoding(r.ColorEncoding, TransferSRGB) && (r.ColorChannels == 1 || targetCE.ColorSpace == ColorSpaceRGB) {
				srcMode = fusedSrcSRGB
				canFuse = true
			}
			if canFuse {
				nPix := int(nPixU)
				alphaIdx := r.AlphaIndex()
				srcPremul := alphaIdx >= 0 && r.ExtraChannels[alphaIdx].AlphaAssociated
				dstGray := targetCE.ColorSpace == ColorSpaceGray
				if srcMode == fusedSrcSRGB && (r.ColorChannels == 1) == dstGray && (!o.UnpremultiplyAlpha || !srcPremul) {
					if len(r.Planes) == 0 && len(r.IntPlanes) >= r.ColorChannels {
						okInt := true
						for c := range r.ColorChannels {
							if len(r.IntPlanes[c]) < nPix {
								okInt = false
								break
							}
						}
						if !okInt {
							return nil, formatErr("raster", "truncated raster planes")
						}
						return r.Image(), nil
					}
					srcPlanes := r.floatPlanes(nPix)
					if len(srcPlanes) < r.ColorChannels {
						return nil, formatErr("raster", "missing raster planes")
					}
					for c := range r.ColorChannels {
						if len(srcPlanes[c]) < nPix {
							return nil, formatErr("raster", "truncated raster planes")
						}
					}
					return r.Image(), nil
				}
				srcPlanes := r.floatPlanes(nPix)
				if len(srcPlanes) < r.ColorChannels {
					return nil, formatErr("raster", "missing raster planes")
				}
				for c := range r.ColorChannels {
					if len(srcPlanes[c]) < nPix {
						return nil, formatErr("raster", "truncated raster planes")
					}
				}
				var aPlane []float32
				if alphaIdx >= 0 && r.ColorChannels+alphaIdx < len(srcPlanes) && len(srcPlanes[r.ColorChannels+alphaIdx]) >= nPix {
					aPlane = srcPlanes[r.ColorChannels+alphaIdx]
				} else {
					srcPremul = false
				}
				highDepth := r.BitDepth.FloatSample || r.BitDepth.BitsPerSample > 8
				if alphaIdx >= 0 && (r.ExtraChannels[alphaIdx].BitDepth.FloatSample || r.ExtraChannels[alphaIdx].BitDepth.BitsPerSample > 8) {
					highDepth = true
				}
				cfg := fusedSRGBConfig{
					w:               r.Width,
					h:               r.Height,
					rPlane:          srcPlanes[0],
					aPlane:          aPlane,
					srcMode:         srcMode,
					srcGray:         r.ColorChannels == 1,
					dstGray:         dstGray,
					highDepth:       highDepth,
					unpremulBefore:  srcPremul && (o.UnpremultiplyAlpha || srcMode != fusedSrcSRGB),
					repremulAfter:   srcPremul && !o.UnpremultiplyAlpha && srcMode != fusedSrcSRGB,
					outPremul:       srcPremul && !o.UnpremultiplyAlpha,
					oim:             r.OpsinInverseMatrix,
					intensityTarget: r.ToneMapping.IntensityTarget,
				}
				if r.ColorChannels >= 3 {
					cfg.gPlane = srcPlanes[1]
					cfg.bPlane = srcPlanes[2]
				}
				return packFusedSRGBImage(cfg), nil
			}
		}
	}
	if o.CMS == nil && !o.RenderSpotColor && (r.ColorChannels == 1 || r.ColorChannels == 3) {
		img, ok, err := displayRasterBanded(ctx, r, dstCE, o)
		if err != nil {
			return nil, err
		}
		if ok {
			return img, nil
		}
	}
	conv, err := r.ConvertColor(ctx, &ColorConvertOptions{
		OutputColorEncoding: dstCE,
		OutputICCProfile:    o.OutputICCProfile,
		DisplayNits:         o.DisplayNits,
		CMS:                 o.CMS,
		UnpremultiplyAlpha:  o.UnpremultiplyAlpha,
		RenderSpotColor:     o.RenderSpotColor,
	})
	if err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return conv.Image(), nil
}

// imageFromIntPlanes 在仅持有无损8位或16位整数平面且无CMYK黑版时直接输出标准库image.Image，避免浮点平面分配
// 入参: nPix 单平面像素总数, alphaIdx Alpha通道索引, highDepth 是否输出16位高色深图像
// 返回: image.Image 转换后的标准库图像, bool 是否命中整数直通快路径
func (r *Raster) imageFromIntPlanes(nPix, alphaIdx int, highDepth bool) (image.Image, bool) {
	if r.BitDepth.FloatSample || (r.BitDepth.BitsPerSample != 8 && r.BitDepth.BitsPerSample != 16) {
		return nil, false
	}
	if len(r.IntPlanes) < r.ColorChannels {
		return nil, false
	}
	bps := r.BitDepth.BitsPerSample
	if (bps == 16) != highDepth {
		return nil, false
	}
	var aInt []int32
	premul := false
	if alphaIdx >= 0 {
		chIdx := r.ColorChannels + alphaIdx
		if chIdx >= len(r.IntPlanes) || len(r.IntPlanes[chIdx]) < nPix {
			return nil, false
		}
		ecBD := r.ExtraChannels[alphaIdx].BitDepth
		if ecBD.FloatSample || ecBD.BitsPerSample != bps {
			return nil, false
		}
		aInt = r.IntPlanes[chIdx]
		premul = r.ExtraChannels[alphaIdx].AlphaAssociated
	}
	w, h := r.Width, r.Height
	rect := image.Rect(0, 0, w, h)
	if r.ColorChannels == 1 && alphaIdx < 0 {
		yP := r.IntPlanes[0]
		if len(yP) < nPix {
			return nil, false
		}
		if highDepth {
			img := image.NewGray16(rect)
			parallelRows(w, h, func(y0, y1 int) {
				for y := y0; y < y1; y++ {
					sRow := yP[y*w : (y+1)*w]
					dRow := img.Pix[y*img.Stride : y*img.Stride+w*2]
					for x, sv := range sRow {
						v := clampInt32ToU16(sv)
						dRow[x*2] = byte(v >> 8)
						dRow[x*2+1] = byte(v)
					}
				}
			})
			return img, true
		}
		img := image.NewGray(rect)
		parallelRows(w, h, func(y0, y1 int) {
			for y := y0; y < y1; y++ {
				sRow := yP[y*w : (y+1)*w]
				dRow := img.Pix[y*img.Stride : y*img.Stride+w]
				for x, sv := range sRow {
					dRow[x] = clampInt32ToU8(sv)
				}
			}
		})
		return img, true
	}
	var rInt, gInt, bInt []int32
	if r.ColorChannels == 1 {
		rInt, gInt, bInt = r.IntPlanes[0], r.IntPlanes[0], r.IntPlanes[0]
	} else if len(r.IntPlanes) >= 3 {
		rInt, gInt, bInt = r.IntPlanes[0], r.IntPlanes[1], r.IntPlanes[2]
	}
	if len(rInt) < nPix || len(gInt) < nPix || len(bInt) < nPix {
		return nil, false
	}
	if highDepth {
		if premul {
			img := image.NewRGBA64(rect)
			parallelRows(w, h, func(y0, y1 int) {
				for y := y0; y < y1; y++ {
					off := y * w
					dRow := img.Pix[y*img.Stride : y*img.Stride+w*8]
					for x := range w {
						av := clampInt32ToU16(aInt[off+x])
						rv := min(clampInt32ToU16(rInt[off+x]), av)
						gv := min(clampInt32ToU16(gInt[off+x]), av)
						bv := min(clampInt32ToU16(bInt[off+x]), av)
						o := x * 8
						dRow[o], dRow[o+1] = byte(rv>>8), byte(rv)
						dRow[o+2], dRow[o+3] = byte(gv>>8), byte(gv)
						dRow[o+4], dRow[o+5] = byte(bv>>8), byte(bv)
						dRow[o+6], dRow[o+7] = byte(av>>8), byte(av)
					}
				}
			})
			return img, true
		}
		img := image.NewNRGBA64(rect)
		parallelRows(w, h, func(y0, y1 int) {
			for y := y0; y < y1; y++ {
				off := y * w
				dRow := img.Pix[y*img.Stride : y*img.Stride+w*8]
				if aInt != nil {
					for x := range w {
						rv := clampInt32ToU16(rInt[off+x])
						gv := clampInt32ToU16(gInt[off+x])
						bv := clampInt32ToU16(bInt[off+x])
						av := clampInt32ToU16(aInt[off+x])
						o := x * 8
						dRow[o], dRow[o+1] = byte(rv>>8), byte(rv)
						dRow[o+2], dRow[o+3] = byte(gv>>8), byte(gv)
						dRow[o+4], dRow[o+5] = byte(bv>>8), byte(bv)
						dRow[o+6], dRow[o+7] = byte(av>>8), byte(av)
					}
				} else {
					for x := range w {
						rv := clampInt32ToU16(rInt[off+x])
						gv := clampInt32ToU16(gInt[off+x])
						bv := clampInt32ToU16(bInt[off+x])
						o := x * 8
						dRow[o], dRow[o+1] = byte(rv>>8), byte(rv)
						dRow[o+2], dRow[o+3] = byte(gv>>8), byte(gv)
						dRow[o+4], dRow[o+5] = byte(bv>>8), byte(bv)
						dRow[o+6], dRow[o+7] = 0xff, 0xff
					}
				}
			}
		})
		return img, true
	}
	if premul {
		img := image.NewRGBA(rect)
		parallelRows(w, h, func(y0, y1 int) {
			p0 := y0 * w
			cnt := (y1 - y0) * w
			pa := packInt32RowArgs{r: &rInt[p0], g: &gInt[p0], b: &bInt[p0], a: &aInt[p0], dst: &img.Pix[p0*4], n: int64(cnt), premul: 1}
			packInt32ToNRGBA8SIMD(&pa)
		})
		return img, true
	}
	img := image.NewNRGBA(rect)
	parallelRows(w, h, func(y0, y1 int) {
		p0 := y0 * w
		cnt := (y1 - y0) * w
		var aPtr *int32
		if aInt != nil {
			aPtr = &aInt[p0]
		}
		pa := packInt32RowArgs{r: &rInt[p0], g: &gInt[p0], b: &bInt[p0], a: aPtr, dst: &img.Pix[p0*4], n: int64(cnt)}
		packInt32ToNRGBA8SIMD(&pa)
	})
	return img, true
}

// Image 将Raster转换为最匹配的标准库image.Image
// 返回: image.Image 转换后的标准库图像
func (r *Raster) Image() image.Image {
	if r == nil || r.Width <= 0 || r.Height <= 0 || r.ColorChannels <= 0 || (len(r.Planes) == 0 && len(r.IntPlanes) == 0) {
		return image.NewNRGBA(image.Rectangle{})
	}
	hi, nPixU := bits.Mul(uint(r.Width), uint(r.Height))
	if hi != 0 || nPixU > uint(int(^uint(0)>>1)) {
		return image.NewNRGBA(image.Rectangle{})
	}
	nPix := int(nPixU)
	alphaIdx := r.AlphaIndex()
	blackIdx := r.BlackIndex()
	highDepth := r.BitDepth.FloatSample || r.BitDepth.BitsPerSample > 8
	if alphaIdx >= 0 && (r.ExtraChannels[alphaIdx].BitDepth.FloatSample || r.ExtraChannels[alphaIdx].BitDepth.BitsPerSample > 8) {
		highDepth = true
	}
	if blackIdx >= 0 && (r.ExtraChannels[blackIdx].BitDepth.FloatSample || r.ExtraChannels[blackIdx].BitDepth.BitsPerSample > 8) {
		highDepth = true
	}
	if len(r.Planes) == 0 && blackIdx < 0 {
		if img, ok := r.imageFromIntPlanes(nPix, alphaIdx, highDepth); ok {
			return img
		}
	}
	planes := r.floatPlanes(nPix)
	w, h := r.Width, r.Height
	rect := image.Rect(0, 0, w, h)
	if r.ColorChannels == 3 && blackIdx >= 0 && len(planes) > 3+blackIdx {
		cPlane := planes[0]
		mPlane := planes[1]
		yPlane := planes[2]
		kPlane := planes[3+blackIdx]
		if len(cPlane) < nPix || len(mPlane) < nPix || len(yPlane) < nPix || len(kPlane) < nPix {
			return image.NewNRGBA(image.Rectangle{})
		}
		if alphaIdx < 0 && !highDepth {
			img := image.NewCMYK(rect)
			parallelRows(w, h, func(y0, y1 int) {
				for y := y0; y < y1; y++ {
					rowOff := y * w
					dstOff := y * img.Stride
					for x := range w {
						o := dstOff + x*4
						img.Pix[o] = 255 - floatToUint8(cPlane[rowOff+x])
						img.Pix[o+1] = 255 - floatToUint8(mPlane[rowOff+x])
						img.Pix[o+2] = 255 - floatToUint8(yPlane[rowOff+x])
						img.Pix[o+3] = 255 - floatToUint8(kPlane[rowOff+x])
					}
				}
			})
			return img
		}
		var aPlane []float32
		var premul bool
		if alphaIdx >= 0 && 3+alphaIdx < len(planes) && len(planes[3+alphaIdx]) >= nPix {
			aPlane = planes[3+alphaIdx]
			premul = r.ExtraChannels[alphaIdx].AlphaAssociated
		}
		if highDepth {
			if premul {
				img := image.NewRGBA64(rect)
				parallelRows(w, h, func(y0, y1 int) {
					for y := y0; y < y1; y++ {
						rowOff := y * w
						dstOff := y * img.Stride
						for x := range w {
							af := clamp01(float64(aPlane[rowOff+x]))
							av := floatToUint16(aPlane[rowOff+x])
							var rv, gv, bv uint16
							if af > 1e-6 {
								kv := clamp01(float64(kPlane[rowOff+x]) / af)
								rv = min(floatToUint16(float32(clamp01(float64(cPlane[rowOff+x]))*kv)), av)
								gv = min(floatToUint16(float32(clamp01(float64(mPlane[rowOff+x]))*kv)), av)
								bv = min(floatToUint16(float32(clamp01(float64(yPlane[rowOff+x]))*kv)), av)
							}
							o := dstOff + x*8
							img.Pix[o] = byte(rv >> 8)
							img.Pix[o+1] = byte(rv)
							img.Pix[o+2] = byte(gv >> 8)
							img.Pix[o+3] = byte(gv)
							img.Pix[o+4] = byte(bv >> 8)
							img.Pix[o+5] = byte(bv)
							img.Pix[o+6] = byte(av >> 8)
							img.Pix[o+7] = byte(av)
						}
					}
				})
				return img
			}
			img := image.NewNRGBA64(rect)
			parallelRows(w, h, func(y0, y1 int) {
				for y := y0; y < y1; y++ {
					rowOff := y * w
					dstOff := y * img.Stride
					for x := range w {
						kv := clamp01(float64(kPlane[rowOff+x]))
						rv := floatToUint16(float32(clamp01(float64(cPlane[rowOff+x])) * kv))
						gv := floatToUint16(float32(clamp01(float64(mPlane[rowOff+x])) * kv))
						bv := floatToUint16(float32(clamp01(float64(yPlane[rowOff+x])) * kv))
						av := uint16(0xffff)
						if aPlane != nil {
							av = floatToUint16(aPlane[rowOff+x])
						}
						o := dstOff + x*8
						img.Pix[o] = byte(rv >> 8)
						img.Pix[o+1] = byte(rv)
						img.Pix[o+2] = byte(gv >> 8)
						img.Pix[o+3] = byte(gv)
						img.Pix[o+4] = byte(bv >> 8)
						img.Pix[o+5] = byte(bv)
						img.Pix[o+6] = byte(av >> 8)
						img.Pix[o+7] = byte(av)
					}
				}
			})
			return img
		}
		if premul {
			img := image.NewRGBA(rect)
			parallelRows(w, h, func(y0, y1 int) {
				for y := y0; y < y1; y++ {
					rowOff := y * w
					dstOff := y * img.Stride
					for x := range w {
						af := clamp01(float64(aPlane[rowOff+x]))
						av := floatToUint8(aPlane[rowOff+x])
						o := dstOff + x*4
						if af > 1e-6 {
							kv := clamp01(float64(kPlane[rowOff+x]) / af)
							img.Pix[o] = min(floatToUint8(float32(clamp01(float64(cPlane[rowOff+x]))*kv)), av)
							img.Pix[o+1] = min(floatToUint8(float32(clamp01(float64(mPlane[rowOff+x]))*kv)), av)
							img.Pix[o+2] = min(floatToUint8(float32(clamp01(float64(yPlane[rowOff+x]))*kv)), av)
						}
						img.Pix[o+3] = av
					}
				}
			})
			return img
		}
		img := image.NewNRGBA(rect)
		parallelRows(w, h, func(y0, y1 int) {
			for y := y0; y < y1; y++ {
				rowOff := y * w
				dstOff := y * img.Stride
				for x := range w {
					kv := clamp01(float64(kPlane[rowOff+x]))
					o := dstOff + x*4
					img.Pix[o] = floatToUint8(float32(clamp01(float64(cPlane[rowOff+x])) * kv))
					img.Pix[o+1] = floatToUint8(float32(clamp01(float64(mPlane[rowOff+x])) * kv))
					img.Pix[o+2] = floatToUint8(float32(clamp01(float64(yPlane[rowOff+x])) * kv))
					if aPlane != nil {
						img.Pix[o+3] = floatToUint8(aPlane[rowOff+x])
					} else {
						img.Pix[o+3] = 255
					}
				}
			}
		})
		return img
	}
	if r.ColorChannels == 1 && alphaIdx < 0 {
		yPlane := planes[0]
		if len(yPlane) < nPix {
			return image.NewNRGBA(image.Rectangle{})
		}
		if highDepth {
			img := image.NewGray16(rect)
			parallelRows(w, h, func(y0, y1 int) {
				for y := y0; y < y1; y++ {
					rowOff := y * w
					dstOff := y * img.Stride
					for x := range w {
						v := floatToUint16(yPlane[rowOff+x])
						img.Pix[dstOff+x*2] = byte(v >> 8)
						img.Pix[dstOff+x*2+1] = byte(v)
					}
				}
			})
			return img
		}
		img := image.NewGray(rect)
		parallelRows(w, h, func(y0, y1 int) {
			p0 := y0 * w
			cnt := (y1 - y0) * w
			pa := packFloat32RowArgs{r: &yPlane[p0], dst: &img.Pix[p0], n: int64(cnt)}
			packFloat32ToGray8SIMD(&pa)
		})
		return img
	}
	var rPlane, gPlane, bPlane, aPlane []float32
	if r.ColorChannels == 1 {
		rPlane = planes[0]
		gPlane = planes[0]
		bPlane = planes[0]
	} else if len(planes) >= 3 {
		rPlane = planes[0]
		gPlane = planes[1]
		bPlane = planes[2]
	}
	if len(rPlane) < nPix || len(gPlane) < nPix || len(bPlane) < nPix {
		return image.NewNRGBA(image.Rectangle{})
	}
	var premul bool
	if alphaIdx >= 0 && r.ColorChannels+alphaIdx < len(planes) && len(planes[r.ColorChannels+alphaIdx]) >= nPix {
		aPlane = planes[r.ColorChannels+alphaIdx]
		premul = r.ExtraChannels[alphaIdx].AlphaAssociated
	}
	if highDepth {
		if premul {
			img := image.NewRGBA64(rect)
			parallelRows(w, h, func(y0, y1 int) {
				p0 := y0 * w
				cnt := (y1 - y0) * w
				pa := packFloat32RowArgs{r: &rPlane[p0], g: &gPlane[p0], b: &bPlane[p0], a: &aPlane[p0], dst: &img.Pix[p0*8], n: int64(cnt), premul: 1}
				packFloat32ToNRGBA64SIMD(&pa)
			})
			return img
		}
		img := image.NewNRGBA64(rect)
		parallelRows(w, h, func(y0, y1 int) {
			p0 := y0 * w
			cnt := (y1 - y0) * w
			var aPtr *float32
			if aPlane != nil {
				aPtr = &aPlane[p0]
			}
			pa := packFloat32RowArgs{r: &rPlane[p0], g: &gPlane[p0], b: &bPlane[p0], a: aPtr, dst: &img.Pix[p0*8], n: int64(cnt)}
			packFloat32ToNRGBA64SIMD(&pa)
		})
		return img
	}
	if premul {
		img := image.NewRGBA(rect)
		parallelRows(w, h, func(y0, y1 int) {
			p0 := y0 * w
			cnt := (y1 - y0) * w
			pa := packFloat32RowArgs{r: &rPlane[p0], g: &gPlane[p0], b: &bPlane[p0], a: &aPlane[p0], dst: &img.Pix[p0*4], n: int64(cnt), premul: 1}
			packFloat32ToRGBA8SIMD(&pa)
		})
		return img
	}
	img := image.NewNRGBA(rect)
	parallelRows(w, h, func(y0, y1 int) {
		p0 := y0 * w
		cnt := (y1 - y0) * w
		var aPtr *float32
		if aPlane != nil {
			aPtr = &aPlane[p0]
		}
		pa := packFloat32RowArgs{r: &rPlane[p0], g: &gPlane[p0], b: &bPlane[p0], a: aPtr, dst: &img.Pix[p0*4], n: int64(cnt)}
		packFloat32ToNRGBA8SIMD(&pa)
	})
	return img
}

// Channels 返回像素格式对应的交错通道数量
// 返回: int 通道数，未知布局时返回0
func (f PixelFormat) Channels() int {
	switch f.Layout {
	case PixelGray:
		return 1
	case PixelGrayAlpha:
		return 2
	case PixelRGB, PixelBGR:
		return 3
	case PixelRGBA, PixelBGRA, PixelCMYK, PixelARGB, PixelABGR, PixelRGBX, PixelBGRX:
		return 4
	case PixelCMYKA:
		return 5
	default:
		return 0
	}
}

// BytesPerPixel 返回像素格式单个像素占用的字节数
// 返回: int 单像素字节数，格式非法时返回0
func (f PixelFormat) BytesPerPixel() int {
	ch := f.Channels()
	if ch == 0 {
		return 0
	}
	switch f.SampleType {
	case SampleUint8:
		return ch
	case SampleUint16, SampleFloat16:
		return ch * 2
	case SampleFloat32:
		return ch * 4
	default:
		return 0
	}
}

// packIntToBuffer 在仅持有无损8位或16位整数平面且格式匹配时直接多核打包至PixelBuffer，避免浮点平面物化
// 入参: dst 目标像素缓冲区, nPix 单平面像素总数, stride 行步长, alphaIdx Alpha通道索引, bo 字节序
// 返回: bool 是否命中整数直通打包快路径
func (r *Raster) packIntToBuffer(dst *PixelBuffer, nPix, stride, alphaIdx int, bo binary.ByteOrder) bool {
	if r.BitDepth.FloatSample || len(r.IntPlanes) < r.ColorChannels {
		return false
	}
	st := dst.Format.SampleType
	layout := dst.Format.Layout
	if layout == PixelCMYK || layout == PixelCMYKA {
		return false
	}
	if r.ColorChannels >= 3 && (layout == PixelGray || layout == PixelGrayAlpha) {
		return false
	}
	if st != SampleUint8 && st != SampleUint16 {
		return false
	}
	wantBPS := uint32(8)
	if st == SampleUint16 {
		wantBPS = 16
	}
	if r.BitDepth.BitsPerSample != wantBPS {
		return false
	}
	hasDstAlpha := layout == PixelGrayAlpha || layout == PixelRGBA || layout == PixelBGRA || layout == PixelARGB || layout == PixelABGR
	wantPremul := hasDstAlpha && dst.Format.Premultiplied
	var aP []int32
	srcPremul := false
	if alphaIdx >= 0 {
		chIdx := r.ColorChannels + alphaIdx
		if chIdx >= len(r.IntPlanes) || len(r.IntPlanes[chIdx]) < nPix {
			return false
		}
		ecBD := r.ExtraChannels[alphaIdx].BitDepth
		if ecBD.FloatSample || ecBD.BitsPerSample != wantBPS {
			return false
		}
		aP = r.IntPlanes[chIdx]
		srcPremul = r.ExtraChannels[alphaIdx].AlphaAssociated
	}
	if aP != nil && ((!hasDstAlpha && srcPremul) || (hasDstAlpha && wantPremul != srcPremul)) {
		return false
	}
	rP := r.IntPlanes[0]
	var gP, bP []int32
	if r.ColorChannels >= 3 {
		gP, bP = r.IntPlanes[1], r.IntPlanes[2]
	} else {
		gP, bP = rP, rP
	}
	if len(rP) < nPix || len(gP) < nPix || len(bP) < nPix {
		return false
	}
	w, h := r.Width, r.Height
	data := dst.Data
	if st == SampleUint8 {
		if layout == PixelRGBA && !srcPremul {
			parallelRows(w, h, func(y0, y1 int) {
				if stride == w*4 {
					p0 := y0 * w
					var aPtr *int32
					if aP != nil {
						aPtr = &aP[p0]
					}
					pa := packInt32RowArgs{r: &rP[p0], g: &gP[p0], b: &bP[p0], a: aPtr, dst: &data[p0*4], n: int64((y1 - y0) * w)}
					packInt32ToNRGBA8SIMD(&pa)
					return
				}
				for y := y0; y < y1; y++ {
					in := y * w
					var aPtr *int32
					if aP != nil {
						aPtr = &aP[in]
					}
					pa := packInt32RowArgs{r: &rP[in], g: &gP[in], b: &bP[in], a: aPtr, dst: &data[y*stride], n: int64(w)}
					packInt32ToNRGBA8SIMD(&pa)
				}
			})
			return true
		}
		parallelRows(w, h, func(y0, y1 int) {
			for y := y0; y < y1; y++ {
				in := y * w
				out := data[y*stride:]
				switch layout {
				case PixelGray:
					for x := range w {
						out[x] = clampInt32ToU8(rP[in+x])
					}
				case PixelGrayAlpha:
					if aP != nil {
						for x := range w {
							o := x * 2
							out[o] = clampInt32ToU8(rP[in+x])
							out[o+1] = clampInt32ToU8(aP[in+x])
						}
					} else {
						for x := range w {
							o := x * 2
							out[o] = clampInt32ToU8(rP[in+x])
							out[o+1] = 255
						}
					}
				case PixelRGB:
					for x := range w {
						o := x * 3
						out[o] = clampInt32ToU8(rP[in+x])
						out[o+1] = clampInt32ToU8(gP[in+x])
						out[o+2] = clampInt32ToU8(bP[in+x])
					}
				case PixelBGR:
					for x := range w {
						o := x * 3
						out[o] = clampInt32ToU8(bP[in+x])
						out[o+1] = clampInt32ToU8(gP[in+x])
						out[o+2] = clampInt32ToU8(rP[in+x])
					}
				case PixelRGBA:
					if aP != nil {
						for x := range w {
							o := x * 4
							out[o] = clampInt32ToU8(rP[in+x])
							out[o+1] = clampInt32ToU8(gP[in+x])
							out[o+2] = clampInt32ToU8(bP[in+x])
							out[o+3] = clampInt32ToU8(aP[in+x])
						}
					} else {
						for x := range w {
							o := x * 4
							out[o] = clampInt32ToU8(rP[in+x])
							out[o+1] = clampInt32ToU8(gP[in+x])
							out[o+2] = clampInt32ToU8(bP[in+x])
							out[o+3] = 255
						}
					}
				case PixelBGRA:
					if aP != nil {
						for x := range w {
							o := x * 4
							out[o] = clampInt32ToU8(bP[in+x])
							out[o+1] = clampInt32ToU8(gP[in+x])
							out[o+2] = clampInt32ToU8(rP[in+x])
							out[o+3] = clampInt32ToU8(aP[in+x])
						}
					} else {
						for x := range w {
							o := x * 4
							out[o] = clampInt32ToU8(bP[in+x])
							out[o+1] = clampInt32ToU8(gP[in+x])
							out[o+2] = clampInt32ToU8(rP[in+x])
							out[o+3] = 255
						}
					}
				case PixelARGB:
					if aP != nil {
						for x := range w {
							o := x * 4
							out[o] = clampInt32ToU8(aP[in+x])
							out[o+1] = clampInt32ToU8(rP[in+x])
							out[o+2] = clampInt32ToU8(gP[in+x])
							out[o+3] = clampInt32ToU8(bP[in+x])
						}
					} else {
						for x := range w {
							o := x * 4
							out[o] = 255
							out[o+1] = clampInt32ToU8(rP[in+x])
							out[o+2] = clampInt32ToU8(gP[in+x])
							out[o+3] = clampInt32ToU8(bP[in+x])
						}
					}
				case PixelABGR:
					if aP != nil {
						for x := range w {
							o := x * 4
							out[o] = clampInt32ToU8(aP[in+x])
							out[o+1] = clampInt32ToU8(bP[in+x])
							out[o+2] = clampInt32ToU8(gP[in+x])
							out[o+3] = clampInt32ToU8(rP[in+x])
						}
					} else {
						for x := range w {
							o := x * 4
							out[o] = 255
							out[o+1] = clampInt32ToU8(bP[in+x])
							out[o+2] = clampInt32ToU8(gP[in+x])
							out[o+3] = clampInt32ToU8(rP[in+x])
						}
					}
				case PixelRGBX:
					for x := range w {
						o := x * 4
						out[o] = clampInt32ToU8(rP[in+x])
						out[o+1] = clampInt32ToU8(gP[in+x])
						out[o+2] = clampInt32ToU8(bP[in+x])
						out[o+3] = 255
					}
				case PixelBGRX:
					for x := range w {
						o := x * 4
						out[o] = clampInt32ToU8(bP[in+x])
						out[o+1] = clampInt32ToU8(gP[in+x])
						out[o+2] = clampInt32ToU8(rP[in+x])
						out[o+3] = 255
					}
				}
			}
		})
		return true
	}
	parallelRows(w, h, func(y0, y1 int) {
		for y := y0; y < y1; y++ {
			in := y * w
			out := data[y*stride:]
			switch layout {
			case PixelGray:
				for x := range w {
					bo.PutUint16(out[x*2:x*2+2], clampInt32ToU16(rP[in+x]))
				}
			case PixelGrayAlpha:
				for x := range w {
					o := x * 4
					av := uint16(65535)
					if aP != nil {
						av = clampInt32ToU16(aP[in+x])
					}
					bo.PutUint16(out[o:o+2], clampInt32ToU16(rP[in+x]))
					bo.PutUint16(out[o+2:o+4], av)
				}
			case PixelRGB:
				for x := range w {
					o := x * 6
					bo.PutUint16(out[o:o+2], clampInt32ToU16(rP[in+x]))
					bo.PutUint16(out[o+2:o+4], clampInt32ToU16(gP[in+x]))
					bo.PutUint16(out[o+4:o+6], clampInt32ToU16(bP[in+x]))
				}
			case PixelBGR:
				for x := range w {
					o := x * 6
					bo.PutUint16(out[o:o+2], clampInt32ToU16(bP[in+x]))
					bo.PutUint16(out[o+2:o+4], clampInt32ToU16(gP[in+x]))
					bo.PutUint16(out[o+4:o+6], clampInt32ToU16(rP[in+x]))
				}
			case PixelRGBA:
				for x := range w {
					o := x * 8
					av := uint16(65535)
					if aP != nil {
						av = clampInt32ToU16(aP[in+x])
					}
					bo.PutUint16(out[o:o+2], clampInt32ToU16(rP[in+x]))
					bo.PutUint16(out[o+2:o+4], clampInt32ToU16(gP[in+x]))
					bo.PutUint16(out[o+4:o+6], clampInt32ToU16(bP[in+x]))
					bo.PutUint16(out[o+6:o+8], av)
				}
			case PixelBGRA:
				for x := range w {
					o := x * 8
					av := uint16(65535)
					if aP != nil {
						av = clampInt32ToU16(aP[in+x])
					}
					bo.PutUint16(out[o:o+2], clampInt32ToU16(bP[in+x]))
					bo.PutUint16(out[o+2:o+4], clampInt32ToU16(gP[in+x]))
					bo.PutUint16(out[o+4:o+6], clampInt32ToU16(rP[in+x]))
					bo.PutUint16(out[o+6:o+8], av)
				}
			case PixelARGB:
				for x := range w {
					o := x * 8
					av := uint16(65535)
					if aP != nil {
						av = clampInt32ToU16(aP[in+x])
					}
					bo.PutUint16(out[o:o+2], av)
					bo.PutUint16(out[o+2:o+4], clampInt32ToU16(rP[in+x]))
					bo.PutUint16(out[o+4:o+6], clampInt32ToU16(gP[in+x]))
					bo.PutUint16(out[o+6:o+8], clampInt32ToU16(bP[in+x]))
				}
			case PixelABGR:
				for x := range w {
					o := x * 8
					av := uint16(65535)
					if aP != nil {
						av = clampInt32ToU16(aP[in+x])
					}
					bo.PutUint16(out[o:o+2], av)
					bo.PutUint16(out[o+2:o+4], clampInt32ToU16(bP[in+x]))
					bo.PutUint16(out[o+4:o+6], clampInt32ToU16(gP[in+x]))
					bo.PutUint16(out[o+6:o+8], clampInt32ToU16(rP[in+x]))
				}
			case PixelRGBX:
				for x := range w {
					o := x * 8
					bo.PutUint16(out[o:o+2], clampInt32ToU16(rP[in+x]))
					bo.PutUint16(out[o+2:o+4], clampInt32ToU16(gP[in+x]))
					bo.PutUint16(out[o+4:o+6], clampInt32ToU16(bP[in+x]))
					bo.PutUint16(out[o+6:o+8], 65535)
				}
			case PixelBGRX:
				for x := range w {
					o := x * 8
					bo.PutUint16(out[o:o+2], clampInt32ToU16(bP[in+x]))
					bo.PutUint16(out[o+2:o+4], clampInt32ToU16(gP[in+x]))
					bo.PutUint16(out[o+4:o+6], clampInt32ToU16(rP[in+x]))
					bo.PutUint16(out[o+6:o+8], 65535)
				}
			}
		}
	})
	return true
}

// PackTo 将光栅平面按目标像素格式与行步长打包写入交错像素缓冲，dst.Data为nil时自动分配
// 入参: dst 目标交错像素缓冲
// 返回: error 光栅或缓冲参数无效时返回错误
func (r *Raster) PackTo(dst *PixelBuffer) error {
	if r == nil || dst == nil {
		return formatErr("raster", "nil raster or pixel buffer")
	}
	if r.Width <= 0 || r.Height <= 0 || (r.ColorChannels != 1 && r.ColorChannels != 3) {
		return formatErr("raster", "invalid raster dimensions or planes")
	}
	maxIntU := uint(int(^uint(0) >> 1))
	hiP, nPixU := bits.Mul(uint(r.Width), uint(r.Height))
	if hiP != 0 || nPixU > maxIntU {
		return formatErr("raster", "raster dimensions overflow")
	}
	nPix := int(nPixU)
	bpp := dst.Format.BytesPerPixel()
	if bpp == 0 {
		return formatErr("raster", "unsupported pixel format")
	}
	hiR, rowBytesU := bits.Mul(uint(r.Width), uint(bpp))
	if hiR != 0 || rowBytesU > maxIntU {
		return formatErr("raster", "pixel buffer row bytes overflow")
	}
	rowBytes := int(rowBytesU)
	stride := dst.Stride
	if stride == 0 {
		stride = rowBytes
	}
	if stride < rowBytes {
		return formatErr("raster", "pixel buffer stride smaller than row bytes")
	}
	hiS, prefixBytes := bits.Mul(uint(stride), uint(r.Height-1))
	minBytes, carry := bits.Add(prefixBytes, rowBytesU, 0)
	if hiS != 0 || carry != 0 || minBytes > maxIntU {
		return formatErr("raster", "pixel buffer size overflow")
	}
	if dst.Data == nil {
		hi, totalBytes := bits.Mul(uint(stride), uint(r.Height))
		if hi != 0 || totalBytes > maxIntU {
			return formatErr("raster", "pixel buffer size overflow")
		}
		dst.Data = make([]byte, int(totalBytes))
	} else if uint(len(dst.Data)) < minBytes {
		return formatErr("raster", "pixel buffer data too small")
	}
	bo := dst.Format.ByteOrder
	if bo == nil {
		bo = binary.LittleEndian
	}
	alphaIdx := r.AlphaIndex()
	blackIdx := r.BlackIndex()
	if len(r.Planes) == 0 && blackIdx < 0 && r.packIntToBuffer(dst, nPix, stride, alphaIdx, bo) {
		dst.Width = r.Width
		dst.Height = r.Height
		dst.Stride = stride
		ceCopy := r.ColorEncoding
		dst.ColorEncoding = &ceCopy
		if len(r.ICCProfile) > 0 {
			dst.ICCProfile = append([]byte(nil), r.ICCProfile...)
		} else {
			dst.ICCProfile = nil
		}
		return nil
	}
	planes := r.floatPlanes(nPix)
	if len(planes) < r.ColorChannels {
		return formatErr("raster", "invalid raster dimensions or planes")
	}
	rP := planes[0]
	var gP, bP []float32
	if r.ColorChannels >= 3 {
		gP, bP = planes[1], planes[2]
	} else {
		gP, bP = rP, rP
	}
	if len(rP) < nPix || len(gP) < nPix || len(bP) < nPix {
		return formatErr("raster", "truncated raster planes")
	}
	dst.Width = r.Width
	dst.Height = r.Height
	dst.Stride = stride
	var aP []float32
	srcPremul := false
	if alphaIdx >= 0 && r.ColorChannels+alphaIdx < len(planes) && len(planes[r.ColorChannels+alphaIdx]) >= nPix {
		aP = planes[r.ColorChannels+alphaIdx]
		srcPremul = r.ExtraChannels[alphaIdx].AlphaAssociated
	}
	var kP []float32
	if blackIdx >= 0 && r.ColorChannels+blackIdx < len(planes) && len(planes[r.ColorChannels+blackIdx]) >= nPix {
		kP = planes[r.ColorChannels+blackIdx]
	}
	isFloatDst := dst.Format.SampleType == SampleFloat16 || dst.Format.SampleType == SampleFloat32
	hasDstAlpha := dst.Format.Layout == PixelGrayAlpha || dst.Format.Layout == PixelRGBA ||
		dst.Format.Layout == PixelBGRA || dst.Format.Layout == PixelARGB || dst.Format.Layout == PixelABGR
	wantPremul := hasDstAlpha && dst.Format.Premultiplied
	isGrayDst := dst.Format.Layout == PixelGray || dst.Format.Layout == PixelGrayAlpha
	unpremulForGray := isGrayDst && r.ColorChannels >= 3
	if kP == nil && !unpremulForGray && (aP == nil || (hasDstAlpha && wantPremul == srcPremul) || (!hasDstAlpha && !srcPremul)) {
		if packFloatFast(dst.Data, r.Width, r.Height, stride, rP, gP, bP, aP, dst.Format.SampleType, dst.Format.Layout, bo) {
			ceCopy := r.ColorEncoding
			dst.ColorEncoding = &ceCopy
			if len(r.ICCProfile) > 0 {
				dst.ICCProfile = append([]byte(nil), r.ICCProfile...)
			} else {
				dst.ICCProfile = nil
			}
			return nil
		}
	}
	var grayPrep packGrayPrep
	if unpremulForGray {
		wr, wg, wb := hlgLumaWeights(r.ColorEncoding)
		grayPrep = initPackGrayPrep(r.ColorEncoding, r.ICCProfile, r.ToneMapping.IntensityTarget, wr, wg, wb, r.OpsinInverseMatrix)
	}
	st := dst.Format.SampleType
	layout := dst.Format.Layout
	parallelRows(r.Width, r.Height, func(y0, y1 int) {
		for y := y0; y < y1; y++ {
			rowIn := y * r.Width
			rowOut := y * stride
			for x := range r.Width {
				idx := rowIn + x
				off := rowOut + x*bpp
				rv, gv, bv := rP[idx], gP[idx], bP[idx]
				av := float32(1.0)
				if aP != nil {
					av = aP[idx]
				}
				if layout == PixelCMYK || layout == PixelCMYKA {
					var cVal, mVal, yVal, kVal float32
					ur, ug, ub := float64(rv), float64(gv), float64(bv)
					var uk float64
					if kP != nil {
						uk = float64(kP[idx])
					}
					if srcPremul {
						af := clamp01(float64(av))
						if af > 1e-6 {
							inv := 1.0 / af
							ur *= inv
							ug *= inv
							ub *= inv
							uk *= inv
						} else if kP != nil {
							ur, ug, ub, uk = 1, 1, 1, 1
						} else {
							ur, ug, ub, uk = 0, 0, 0, 0
						}
					}
					if kP != nil {
						if isFloatDst {
							cVal = float32(1.0 - ur)
							mVal = float32(1.0 - ug)
							yVal = float32(1.0 - ub)
							kVal = float32(1.0 - uk)
						} else {
							cVal = float32(1.0 - clamp01(ur))
							mVal = float32(1.0 - clamp01(ug))
							yVal = float32(1.0 - clamp01(ub))
							kVal = float32(1.0 - clamp01(uk))
						}
					} else {
						rc, gc, bc := clamp01(ur), clamp01(ug), clamp01(ub)
						k := 1.0 - max(rc, max(gc, bc))
						if k < 1.0-1e-6 {
							inv := 1.0 / (1.0 - k)
							cVal = float32((1.0 - rc - k) * inv)
							mVal = float32((1.0 - gc - k) * inv)
							yVal = float32((1.0 - bc - k) * inv)
						}
						kVal = float32(k)
					}
					if layout == PixelCMYKA && dst.Format.Premultiplied {
						af := float32(clamp01(float64(av)))
						cVal *= af
						mVal *= af
						yVal *= af
						kVal *= af
					}
					off += packWriteSample(dst.Data[off:], cVal, st, bo)
					off += packWriteSample(dst.Data[off:], mVal, st, bo)
					off += packWriteSample(dst.Data[off:], yVal, st, bo)
					off += packWriteSample(dst.Data[off:], kVal, st, bo)
					if layout == PixelCMYKA {
						packWriteSample(dst.Data[off:], av, st, bo)
					}
					continue
				}
				if kP != nil {
					kv := float32(clamp01(float64(kP[idx])))
					if srcPremul {
						af := clamp01(float64(av))
						if af > 1e-6 {
							kv = float32(clamp01(float64(kP[idx]) / af))
						} else {
							kv = 0
						}
					}
					rv *= kv
					gv *= kv
					bv *= kv
				}
				if aP != nil && (unpremulForGray || !hasDstAlpha) {
					if srcPremul {
						af := float32(clamp01(float64(av)))
						if af > 1e-6 {
							inv := 1.0 / af
							rv *= inv
							gv *= inv
							bv *= inv
						} else {
							rv, gv, bv = 0, 0, 0
						}
					}
				} else if aP != nil && hasDstAlpha && wantPremul != srcPremul {
					af := float32(clamp01(float64(av)))
					if wantPremul {
						rv *= af
						gv *= af
						bv *= af
					} else if af > 1e-6 {
						inv := 1.0 / af
						rv *= inv
						gv *= inv
						bv *= inv
					} else {
						rv, gv, bv = 0, 0, 0
					}
				}
				switch layout {
				case PixelGray:
					lv := rv
					if r.ColorChannels >= 3 {
						lv = packRGBToGray(rv, gv, bv, r.ColorEncoding, &grayPrep)
					}
					packWriteSample(dst.Data[off:], lv, st, bo)
				case PixelGrayAlpha:
					lv := rv
					if r.ColorChannels >= 3 {
						lv = packRGBToGray(rv, gv, bv, r.ColorEncoding, &grayPrep)
						if wantPremul {
							lv *= float32(clamp01(float64(av)))
						}
					}
					off += packWriteSample(dst.Data[off:], lv, st, bo)
					packWriteSample(dst.Data[off:], av, st, bo)
				case PixelRGB:
					off += packWriteSample(dst.Data[off:], rv, st, bo)
					off += packWriteSample(dst.Data[off:], gv, st, bo)
					packWriteSample(dst.Data[off:], bv, st, bo)
				case PixelRGBA:
					off += packWriteSample(dst.Data[off:], rv, st, bo)
					off += packWriteSample(dst.Data[off:], gv, st, bo)
					off += packWriteSample(dst.Data[off:], bv, st, bo)
					packWriteSample(dst.Data[off:], av, st, bo)
				case PixelBGR:
					off += packWriteSample(dst.Data[off:], bv, st, bo)
					off += packWriteSample(dst.Data[off:], gv, st, bo)
					packWriteSample(dst.Data[off:], rv, st, bo)
				case PixelBGRA:
					off += packWriteSample(dst.Data[off:], bv, st, bo)
					off += packWriteSample(dst.Data[off:], gv, st, bo)
					off += packWriteSample(dst.Data[off:], rv, st, bo)
					packWriteSample(dst.Data[off:], av, st, bo)
				case PixelARGB:
					off += packWriteSample(dst.Data[off:], av, st, bo)
					off += packWriteSample(dst.Data[off:], rv, st, bo)
					off += packWriteSample(dst.Data[off:], gv, st, bo)
					packWriteSample(dst.Data[off:], bv, st, bo)
				case PixelABGR:
					off += packWriteSample(dst.Data[off:], av, st, bo)
					off += packWriteSample(dst.Data[off:], bv, st, bo)
					off += packWriteSample(dst.Data[off:], gv, st, bo)
					packWriteSample(dst.Data[off:], rv, st, bo)
				case PixelRGBX:
					off += packWriteSample(dst.Data[off:], rv, st, bo)
					off += packWriteSample(dst.Data[off:], gv, st, bo)
					off += packWriteSample(dst.Data[off:], bv, st, bo)
					packWriteSample(dst.Data[off:], 1.0, st, bo)
				case PixelBGRX:
					off += packWriteSample(dst.Data[off:], bv, st, bo)
					off += packWriteSample(dst.Data[off:], gv, st, bo)
					off += packWriteSample(dst.Data[off:], rv, st, bo)
					packWriteSample(dst.Data[off:], 1.0, st, bo)
				}
			}
		}
	})
	ceCopy := r.ColorEncoding
	dst.ColorEncoding = &ceCopy
	if len(r.ICCProfile) > 0 {
		dst.ICCProfile = append([]byte(nil), r.ICCProfile...)
	} else {
		dst.ICCProfile = nil
	}
	return nil
}

// PackExtraChannelTo 将光栅中指定索引的扩展通道（如深度、专色、选区掩码、热成像或黑色通道）按目标单通道格式打包写入缓冲
// 当dst.Data为nil时自动分配目标字节切片，当dst.Stride为0时按紧凑行步长自动计算，成功时同步覆写dst.Width、dst.Height与dst.Stride
// 入参: extraIdx 扩展通道在ExtraChannels中的索引, dst 目标单通道PixelBuffer（必须为PixelGray布局）
// 返回: error 索引越界、格式不匹配或缓冲区不足时返回错误
func (r *Raster) PackExtraChannelTo(extraIdx int, dst *PixelBuffer) error {
	if r == nil || dst == nil || r.Width <= 0 || r.Height <= 0 || (r.ColorChannels != 1 && r.ColorChannels != 3) {
		return formatErr("raster", "invalid raster or destination buffer")
	}
	if extraIdx < 0 || extraIdx >= len(r.ExtraChannels) {
		return formatErr("raster", "extra channel index out of range")
	}
	if dst.Format.Layout != PixelGray {
		return formatErr("raster", "PackExtraChannelTo requires PixelGray single-channel layout")
	}
	bpp := dst.Format.BytesPerPixel()
	if bpp == 0 {
		return formatErr("raster", "unsupported pixel format")
	}
	maxIntU := uint(int(^uint(0) >> 1))
	hiP, nPixU := bits.Mul(uint(r.Width), uint(r.Height))
	hiR, minStrideU := bits.Mul(uint(r.Width), uint(bpp))
	if hiP != 0 || nPixU > maxIntU || hiR != 0 || minStrideU > maxIntU {
		return formatErr("raster", "destination buffer dimensions overflow")
	}
	nPix := int(nPixU)
	minStride := int(minStrideU)
	planes := r.floatPlanes(nPix)
	chIdx := r.ColorChannels + extraIdx
	if chIdx >= len(planes) || len(planes[chIdx]) < nPix {
		return formatErr("raster", "missing extra channel plane")
	}
	stride := dst.Stride
	if stride == 0 {
		stride = minStride
	}
	if stride < minStride {
		return formatErr("raster", "destination stride smaller than row size")
	}
	hiS, prefixBytes := bits.Mul(uint(stride), uint(r.Height-1))
	minBytes, carry := bits.Add(prefixBytes, minStrideU, 0)
	if hiS != 0 || carry != 0 || minBytes > maxIntU {
		return formatErr("raster", "destination buffer size overflow")
	}
	if dst.Data == nil {
		hiA, allocBytes := bits.Mul(uint(stride), uint(r.Height))
		if hiA != 0 || allocBytes > maxIntU {
			return formatErr("raster", "destination buffer size overflow")
		}
		dst.Data = make([]byte, int(allocBytes))
	} else if uint(len(dst.Data)) < minBytes {
		return formatErr("raster", "destination buffer too small")
	}
	dst.Width = r.Width
	dst.Height = r.Height
	dst.Stride = stride
	bo := dst.Format.ByteOrder
	if bo == nil {
		bo = binary.LittleEndian
	}
	plane := planes[chIdx]
	for y := range r.Height {
		rowBase := y * stride
		rowPix := y * r.Width
		for x := range r.Width {
			v := plane[rowPix+x]
			off := rowBase + x*bpp
			switch dst.Format.SampleType {
			case SampleUint8:
				dst.Data[off] = floatToUint8(v)
			case SampleUint16:
				bo.PutUint16(dst.Data[off:off+2], floatToUint16(v))
			case SampleFloat16:
				bo.PutUint16(dst.Data[off:off+2], f32ToF16IEEE(v))
			default:
				bo.PutUint32(dst.Data[off:off+4], math.Float32bits(v))
			}
		}
	}
	return nil
}

// AddExtraChannelFromBuffer 从单通道PixelBuffer解包像素并追加为光栅的扩展通道（支持U8/U16/F16/F32与自定义字节序）
// 入参: info 扩展通道元信息, src 源单通道PixelBuffer（必须为PixelGray布局且尺寸与光栅一致）
// 返回: int 追加后的扩展通道索引, error 参数非法、尺寸不匹配或缓冲区不足时返回错误
func (r *Raster) AddExtraChannelFromBuffer(info ExtraChannelInfo, src *PixelBuffer) (int, error) {
	if r == nil || src == nil || r.Width <= 0 || r.Height <= 0 || (r.ColorChannels != 1 && r.ColorChannels != 3) {
		return -1, formatErr("raster", "invalid raster or source buffer")
	}
	if src.Format.Layout != PixelGray {
		return -1, formatErr("raster", "AddExtraChannelFromBuffer requires PixelGray single-channel layout")
	}
	if src.Width != r.Width || src.Height != r.Height {
		return -1, formatErr("raster", "extra channel buffer dimensions mismatch raster")
	}
	bpp := src.Format.BytesPerPixel()
	if bpp == 0 {
		return -1, formatErr("raster", "unsupported pixel format")
	}
	maxIntU := uint(int(^uint(0) >> 1))
	hiP, nPixU := bits.Mul(uint(r.Width), uint(r.Height))
	hiR, minStrideU := bits.Mul(uint(src.Width), uint(bpp))
	if hiP != 0 || nPixU > maxIntU || hiR != 0 || minStrideU > maxIntU {
		return -1, formatErr("raster", "extra channel buffer dimensions overflow")
	}
	nPix := int(nPixU)
	minStride := int(minStrideU)
	stride := src.Stride
	if stride == 0 {
		stride = minStride
	}
	if stride < minStride {
		return -1, formatErr("raster", "source extra channel buffer too small")
	}
	hiS, prefixBytes := bits.Mul(uint(stride), uint(src.Height-1))
	minBytes, carry := bits.Add(prefixBytes, minStrideU, 0)
	if hiS != 0 || carry != 0 || minBytes > uint(len(src.Data)) {
		return -1, formatErr("raster", "source extra channel buffer too small")
	}
	bo := src.Format.ByteOrder
	if bo == nil {
		bo = binary.LittleEndian
	}
	if info.BitDepth.BitsPerSample == 0 && !info.BitDepth.FloatSample && info.BitDepth.ExpBits == 0 {
		switch src.Format.SampleType {
		case SampleUint8:
			info.BitDepth = BitDepth{BitsPerSample: 8}
		case SampleUint16:
			info.BitDepth = BitDepth{BitsPerSample: 16}
		case SampleFloat16:
			info.BitDepth = BitDepth{FloatSample: true, BitsPerSample: 16, ExpBits: 5}
		default:
			info.BitDepth = BitDepth{FloatSample: true, BitsPerSample: 32, ExpBits: 8}
		}
	} else if !info.BitDepth.FloatSample {
		if info.BitDepth.BitsPerSample == 0 || info.BitDepth.BitsPerSample > 31 || info.BitDepth.ExpBits != 0 {
			return -1, formatErr("raster", "invalid extra channel integer bit depth")
		}
	} else {
		mantBits := int(info.BitDepth.BitsPerSample) - int(info.BitDepth.ExpBits) - 1
		if info.BitDepth.BitsPerSample < 5 || info.BitDepth.BitsPerSample > 32 || info.BitDepth.ExpBits < 2 || info.BitDepth.ExpBits > 8 || mantBits < 2 || mantBits > 23 {
			return -1, formatErr("raster", "invalid extra channel float bit depth")
		}
	}
	existingCh := r.ColorChannels + len(r.ExtraChannels)
	needRebuild := len(r.Planes) < existingCh
	if !needRebuild {
		for c := range existingCh {
			expPix := nPix
			if c >= r.ColorChannels && r.ExtraChannels[c-r.ColorChannels].DimShift > 0 {
				ds := r.ExtraChannels[c-r.ColorChannels].DimShift
				ecW := (r.Width + (1 << ds) - 1) >> ds
				ecH := (r.Height + (1 << ds) - 1) >> ds
				expPix = ecW * ecH
			}
			if len(r.Planes[c]) < expPix {
				needRebuild = true
				break
			}
		}
	}
	if needRebuild {
		r.Planes = append([][]float32(nil), r.floatPlanes(nPix)...)
		if len(r.Planes) < existingCh {
			return -1, formatErr("raster", "missing existing raster planes")
		}
		for c := range existingCh {
			expPix := nPix
			if c >= r.ColorChannels && r.ExtraChannels[c-r.ColorChannels].DimShift > 0 {
				ds := r.ExtraChannels[c-r.ColorChannels].DimShift
				ecW := (r.Width + (1 << ds) - 1) >> ds
				ecH := (r.Height + (1 << ds) - 1) >> ds
				expPix = ecW * ecH
			}
			if len(r.Planes[c]) < expPix {
				return -1, formatErr("raster", "missing existing raster planes")
			}
		}
	}
	r.Planes = r.Planes[:existingCh]
	fp := make([]float32, nPix)
	var ip []int32
	if len(r.IntPlanes) > 0 && !info.BitDepth.FloatSample {
		ip = make([]int32, nPix)
	}
	directU8 := !info.BitDepth.FloatSample && info.BitDepth.BitsPerSample == 8 && src.Format.SampleType == SampleUint8
	directU16 := !info.BitDepth.FloatSample && info.BitDepth.BitsPerSample == 16 && src.Format.SampleType == SampleUint16
	for y := range r.Height {
		rowBase := y * stride
		rowPix := y * r.Width
		for x := range r.Width {
			off := rowBase + x*bpp
			var fv float32
			var iv int32
			switch src.Format.SampleType {
			case SampleUint8:
				v := src.Data[off]
				fv = float32(v) / 255.0
				iv = int32(v)
			case SampleUint16:
				v := bo.Uint16(src.Data[off : off+2])
				fv = float32(v) / 65535.0
				iv = int32(v)
			case SampleFloat16:
				fv = f16ToF32(bo.Uint16(src.Data[off : off+2]))
			default:
				fv = math.Float32frombits(bo.Uint32(src.Data[off : off+4]))
			}
			fp[rowPix+x] = fv
			if ip != nil {
				if directU8 || directU16 {
					ip[rowPix+x] = iv
				} else {
					ip[rowPix+x] = floatToModularInt(fv, info.BitDepth)
				}
			}
		}
	}
	idx := len(r.ExtraChannels)
	r.ExtraChannels = append(r.ExtraChannels, info)
	r.Planes = append(r.Planes, fp)
	if len(r.IntPlanes) > 0 {
		if len(r.IntPlanes) > existingCh {
			r.IntPlanes = r.IntPlanes[:existingCh]
		}
		for len(r.IntPlanes) < existingCh {
			r.IntPlanes = append(r.IntPlanes, nil)
		}
		r.IntPlanes = append(r.IntPlanes, ip)
	}
	return idx, nil
}

// ApplyOrientation 按指定EXIF方向就地对光栅全部色彩通道与扩展通道平面执行翻转或旋转变换
// 入参: ori 目标EXIF方向枚举（1至8）
// 返回: error 光栅无效或方向枚举非法时返回错误
func (r *Raster) ApplyOrientation(ori Orientation) error {
	if r == nil || r.Width <= 0 || r.Height <= 0 {
		return formatErr("raster", "invalid raster")
	}
	if ori < OrientationIdentity || ori > OrientationRotate90CCW {
		return formatErr("raster", "invalid EXIF orientation")
	}
	if ori == OrientationIdentity {
		return nil
	}
	hi, nPixU := bits.Mul(uint(r.Width), uint(r.Height))
	if hi != 0 || nPixU > uint(int(^uint(0)>>1)) {
		return formatErr("raster", "raster pixel count overflow")
	}
	nPix := int(nPixU)
	srcW, srcH := r.Width, r.Height
	dstW, dstH := srcW, srcH
	if ori >= OrientationTranspose {
		dstW, dstH = srcH, srcW
	}
	planeDims := func(idx, planeLen int) (int, int, bool) {
		if planeLen >= nPix {
			return srcW, srcH, true
		}
		if idx >= r.ColorChannels && idx-r.ColorChannels < len(r.ExtraChannels) {
			if sh := r.ExtraChannels[idx-r.ColorChannels].DimShift; sh > 0 && sh < 30 {
				pw := int((uint64(srcW) + (1 << sh) - 1) >> sh)
				ph := int((uint64(srcH) + (1 << sh) - 1) >> sh)
				if planeLen >= pw*ph {
					return pw, ph, true
				}
			}
		}
		return 0, 0, false
	}
	for i, p := range r.Planes {
		if len(p) == 0 {
			continue
		}
		if _, _, ok := planeDims(i, len(p)); !ok {
			return formatErr("raster", "truncated raster plane")
		}
	}
	for i, p := range r.IntPlanes {
		if len(p) == 0 {
			continue
		}
		if _, _, ok := planeDims(i, len(p)); !ok {
			return formatErr("raster", "truncated raster integer plane")
		}
	}
	for i := range r.Planes {
		if len(r.Planes[i]) == 0 {
			continue
		}
		pw, ph, _ := planeDims(i, len(r.Planes[i]))
		r.Planes[i], _, _ = applyOrientationPlane(r.Planes[i], pw, ph, ori)
	}
	for i := range r.IntPlanes {
		if len(r.IntPlanes[i]) == 0 {
			continue
		}
		pw, ph, _ := planeDims(i, len(r.IntPlanes[i]))
		r.IntPlanes[i], _, _ = applyOrientationPlane(r.IntPlanes[i], pw, ph, ori)
	}
	r.Width = dstW
	r.Height = dstH
	return nil
}

// floatPlanes 按通道融合Planes与IntPlanes返回光栅的浮点像素平面切片
// 入参: nPix 单平面像素总数
// 返回: [][]float32 浮点像素平面切片
func (r *Raster) floatPlanes(nPix int) [][]float32 {
	expectedLen := func(c int) int {
		if c >= r.ColorChannels && c-r.ColorChannels < len(r.ExtraChannels) {
			if sh := r.ExtraChannels[c-r.ColorChannels].DimShift; sh > 0 && sh < 30 && r.Width > 0 && r.Height > 0 {
				pw := int((uint64(r.Width) + (1 << sh) - 1) >> sh)
				ph := int((uint64(r.Height) + (1 << sh) - 1) >> sh)
				return pw * ph
			}
		}
		return nPix
	}
	totalCh := r.ColorChannels + len(r.ExtraChannels)
	if len(r.Planes) >= totalCh && totalCh > 0 {
		complete := true
		for c := range totalCh {
			if len(r.Planes[c]) < expectedLen(c) {
				complete = false
				break
			}
		}
		if complete {
			return r.Planes
		}
	}
	if len(r.IntPlanes) == 0 {
		return r.Planes
	}
	nCh := max(len(r.Planes), len(r.IntPlanes))
	planes := make([][]float32, nCh)
	baseBD := r.BitDepth
	if baseBD.BitsPerSample == 0 {
		baseBD.BitsPerSample = 8
	}
	for c := range nCh {
		need := expectedLen(c)
		if c < len(r.Planes) && len(r.Planes[c]) >= need {
			planes[c] = r.Planes[c]
			continue
		}
		if c >= len(r.IntPlanes) || len(r.IntPlanes[c]) < need {
			continue
		}
		ip := r.IntPlanes[c]
		cnt := need
		if len(ip) >= nPix {
			cnt = nPix
		}
		chBD := baseBD
		if c >= r.ColorChannels && c-r.ColorChannels < len(r.ExtraChannels) && r.ExtraChannels[c-r.ColorChannels].BitDepth.BitsPerSample > 0 {
			chBD = r.ExtraChannels[c-r.ColorChannels].BitDepth
		}
		fp := make([]float32, cnt)
		convertModularIntPlaneToFloatInto(fp, ip[:cnt], chBD)
		planes[c] = fp
	}
	return planes
}
