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
	"image"
	"image/color"
	"math"
)

// Raster 表示解码或待编码的高精度多通道像素平面
// ColorChannels为主色彩通道数（灰度为1，彩色为3），Planes按主通道在前、扩展通道在后排列
// FloatSample为假且IntPlanes非空时，IntPlanes保存精确原始整数样本
type Raster struct {
	Width         int
	Height        int
	ColorChannels int
	BitDepth      BitDepth
	ColorEncoding ColorEncoding
	ICCProfile    []byte
	ExtraChannels []ExtraChannelInfo
	Planes        [][]float32
	IntPlanes     [][]int32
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
	total := colorChannels + len(extra)
	nPix := width * height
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

// Clone 深拷贝整个Raster
// 返回: *Raster 独立的光栅副本（接收者为nil时返回nil）
func (r *Raster) Clone() *Raster {
	if r == nil {
		return nil
	}
	cp := &Raster{
		Width:         r.Width,
		Height:        r.Height,
		ColorChannels: r.ColorChannels,
		BitDepth:      r.BitDepth,
		ColorEncoding: r.ColorEncoding,
		ICCProfile:    append([]byte(nil), r.ICCProfile...),
		ExtraChannels: append([]ExtraChannelInfo(nil), r.ExtraChannels...),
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

// AlphaIndex 返回首个Alpha扩展通道在ExtraChannels中的索引，不存在时返回-1
// 返回: int Alpha通道索引，不存在时返回-1
func (r *Raster) AlphaIndex() int {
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
	for i, ec := range r.ExtraChannels {
		if ec.Type == ExtraChannelBlack {
			return i
		}
	}
	return -1
}

// Image 将Raster转换为最匹配的标准库image.Image
// 返回: image.Image 转换后的标准库图像
func (r *Raster) Image() image.Image {
	if r == nil || r.Width <= 0 || r.Height <= 0 || len(r.Planes) == 0 {
		return image.NewNRGBA(image.Rectangle{})
	}
	rect := image.Rect(0, 0, r.Width, r.Height)
	alphaIdx := r.AlphaIndex()
	blackIdx := r.BlackIndex()
	highDepth := r.BitDepth.FloatSample || r.BitDepth.BitsPerSample > 8
	if r.ColorChannels == 3 && blackIdx >= 0 && len(r.Planes) > 3+blackIdx {
		cPlane := r.Planes[0]
		mPlane := r.Planes[1]
		yPlane := r.Planes[2]
		kPlane := r.Planes[3+blackIdx]
		if alphaIdx < 0 && !highDepth {
			img := image.NewCMYK(rect)
			for y := range r.Height {
				rowOff := y * r.Width
				dstOff := y * img.Stride
				for x := range r.Width {
					o := dstOff + x*4
					img.Pix[o] = 255 - floatToUint8(cPlane[rowOff+x])
					img.Pix[o+1] = 255 - floatToUint8(mPlane[rowOff+x])
					img.Pix[o+2] = 255 - floatToUint8(yPlane[rowOff+x])
					img.Pix[o+3] = 255 - floatToUint8(kPlane[rowOff+x])
				}
			}
			return img
		}
		var aPlane []float32
		if alphaIdx >= 0 && 3+alphaIdx < len(r.Planes) {
			aPlane = r.Planes[3+alphaIdx]
		}
		if highDepth {
			img := image.NewNRGBA64(rect)
			for y := range r.Height {
				rowOff := y * r.Width
				dstOff := y * img.Stride
				for x := range r.Width {
					kv := kPlane[rowOff+x]
					rv := floatToUint16(cPlane[rowOff+x] * kv)
					gv := floatToUint16(mPlane[rowOff+x] * kv)
					bv := floatToUint16(yPlane[rowOff+x] * kv)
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
			return img
		}
		img := image.NewNRGBA(rect)
		for y := range r.Height {
			rowOff := y * r.Width
			dstOff := y * img.Stride
			for x := range r.Width {
				kv := kPlane[rowOff+x]
				o := dstOff + x*4
				img.Pix[o] = floatToUint8(cPlane[rowOff+x] * kv)
				img.Pix[o+1] = floatToUint8(mPlane[rowOff+x] * kv)
				img.Pix[o+2] = floatToUint8(yPlane[rowOff+x] * kv)
				if aPlane != nil {
					img.Pix[o+3] = floatToUint8(aPlane[rowOff+x])
				} else {
					img.Pix[o+3] = 255
				}
			}
		}
		return img
	}
	if r.ColorChannels == 1 && alphaIdx < 0 {
		if highDepth {
			img := image.NewGray16(rect)
			yPlane := r.Planes[0]
			for y := range r.Height {
				rowOff := y * r.Width
				dstOff := y * img.Stride
				for x := range r.Width {
					v := floatToUint16(yPlane[rowOff+x])
					img.Pix[dstOff+x*2] = byte(v >> 8)
					img.Pix[dstOff+x*2+1] = byte(v)
				}
			}
			return img
		}
		img := image.NewGray(rect)
		yPlane := r.Planes[0]
		for y := range r.Height {
			rowOff := y * r.Width
			dstOff := y * img.Stride
			for x := range r.Width {
				img.Pix[dstOff+x] = floatToUint8(yPlane[rowOff+x])
			}
		}
		return img
	}
	var rPlane, gPlane, bPlane, aPlane []float32
	if r.ColorChannels == 1 {
		rPlane = r.Planes[0]
		gPlane = r.Planes[0]
		bPlane = r.Planes[0]
	} else if len(r.Planes) >= 3 {
		rPlane = r.Planes[0]
		gPlane = r.Planes[1]
		bPlane = r.Planes[2]
	}
	var premul bool
	if alphaIdx >= 0 && r.ColorChannels+alphaIdx < len(r.Planes) {
		aPlane = r.Planes[r.ColorChannels+alphaIdx]
		premul = r.ExtraChannels[alphaIdx].AlphaAssociated
	}
	if highDepth {
		if premul {
			img := image.NewRGBA64(rect)
			for y := range r.Height {
				rowOff := y * r.Width
				dstOff := y * img.Stride
				for x := range r.Width {
					rv := floatToUint16(rPlane[rowOff+x])
					gv := floatToUint16(gPlane[rowOff+x])
					bv := floatToUint16(bPlane[rowOff+x])
					av := floatToUint16(aPlane[rowOff+x])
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
			return img
		}
		img := image.NewNRGBA64(rect)
		for y := range r.Height {
			rowOff := y * r.Width
			dstOff := y * img.Stride
			for x := range r.Width {
				rv := floatToUint16(rPlane[rowOff+x])
				gv := floatToUint16(gPlane[rowOff+x])
				bv := floatToUint16(bPlane[rowOff+x])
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
		return img
	}
	if premul {
		img := image.NewRGBA(rect)
		for y := range r.Height {
			rowOff := y * r.Width
			dstOff := y * img.Stride
			for x := range r.Width {
				o := dstOff + x*4
				img.Pix[o] = floatToUint8(rPlane[rowOff+x])
				img.Pix[o+1] = floatToUint8(gPlane[rowOff+x])
				img.Pix[o+2] = floatToUint8(bPlane[rowOff+x])
				img.Pix[o+3] = floatToUint8(aPlane[rowOff+x])
			}
		}
		return img
	}
	img := image.NewNRGBA(rect)
	for y := range r.Height {
		rowOff := y * r.Width
		dstOff := y * img.Stride
		for x := range r.Width {
			o := dstOff + x*4
			img.Pix[o] = floatToUint8(rPlane[rowOff+x])
			img.Pix[o+1] = floatToUint8(gPlane[rowOff+x])
			img.Pix[o+2] = floatToUint8(bPlane[rowOff+x])
			if aPlane != nil {
				img.Pix[o+3] = floatToUint8(aPlane[rowOff+x])
			} else {
				img.Pix[o+3] = 255
			}
		}
	}
	return img
}

// RasterFromImage 将标准库image.Image转换为高精度Raster
// 入参: m 源标准库图像
// 返回: *Raster 转换后的高精度光栅, error 输入为空或范围无效时返回错误
func RasterFromImage(m image.Image) (*Raster, error) {
	if m == nil {
		return nil, formatErr("raster", "nil image")
	}
	bounds := m.Bounds()
	w := bounds.Dx()
	h := bounds.Dy()
	if w <= 0 || h <= 0 {
		return nil, formatErr("raster", "empty image bounds")
	}
	nPix := w * h
	switch img := m.(type) {
	case *image.Gray:
		r := &Raster{
			Width:         w,
			Height:        h,
			ColorChannels: 1,
			BitDepth:      BitDepth{BitsPerSample: 8},
			ColorEncoding: defaultColorEncoding(true),
			Planes:        [][]float32{make([]float32, nPix)},
			IntPlanes:     [][]int32{make([]int32, nPix)},
		}
		const inv255 = 1.0 / 255.0
		for y := range h {
			srcOff := (y+bounds.Min.Y-img.Rect.Min.Y)*img.Stride + (bounds.Min.X - img.Rect.Min.X)
			dstOff := y * w
			for x := range w {
				v := img.Pix[srcOff+x]
				r.IntPlanes[0][dstOff+x] = int32(v)
				r.Planes[0][dstOff+x] = float32(v) * inv255
			}
		}
		return r, nil
	case *image.Gray16:
		r := &Raster{
			Width:         w,
			Height:        h,
			ColorChannels: 1,
			BitDepth:      BitDepth{BitsPerSample: 16},
			ColorEncoding: defaultColorEncoding(true),
			Planes:        [][]float32{make([]float32, nPix)},
			IntPlanes:     [][]int32{make([]int32, nPix)},
		}
		const inv65535 = 1.0 / 65535.0
		for y := range h {
			srcOff := (y+bounds.Min.Y-img.Rect.Min.Y)*img.Stride + (bounds.Min.X-img.Rect.Min.X)*2
			dstOff := y * w
			for x := range w {
				v := uint16(img.Pix[srcOff+x*2])<<8 | uint16(img.Pix[srcOff+x*2+1])
				r.IntPlanes[0][dstOff+x] = int32(v)
				r.Planes[0][dstOff+x] = float32(v) * inv65535
			}
		}
		return r, nil
	case *image.NRGBA:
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
		return rasterFromRGBA8(w, h, bounds, img.Rect, img.Stride, img.Pix, hasAlpha, false), nil
	case *image.RGBA:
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
		return rasterFromRGBA8(w, h, bounds, img.Rect, img.Stride, img.Pix, hasAlpha, hasAlpha), nil
	case *image.NRGBA64:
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
		return rasterFromRGBA16(w, h, bounds, img.Rect, img.Stride, img.Pix, hasAlpha, false), nil
	case *image.RGBA64:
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
		return rasterFromRGBA16(w, h, bounds, img.Rect, img.Stride, img.Pix, hasAlpha, hasAlpha), nil
	case *image.CMYK:
		planes := [][]float32{
			make([]float32, nPix),
			make([]float32, nPix),
			make([]float32, nPix),
			make([]float32, nPix),
		}
		intPlanes := [][]int32{
			make([]int32, nPix),
			make([]int32, nPix),
			make([]int32, nPix),
			make([]int32, nPix),
		}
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
				intPlanes[0][dstOff+x] = ic
				intPlanes[1][dstOff+x] = im
				intPlanes[2][dstOff+x] = iy
				intPlanes[3][dstOff+x] = ik
				planes[0][dstOff+x] = float32(ic) * inv255
				planes[1][dstOff+x] = float32(im) * inv255
				planes[2][dstOff+x] = float32(iy) * inv255
				planes[3][dstOff+x] = float32(ik) * inv255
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
		planes := [][]float32{
			make([]float32, nPix),
			make([]float32, nPix),
			make([]float32, nPix),
		}
		intPlanes := [][]int32{
			make([]int32, nPix),
			make([]int32, nPix),
			make([]int32, nPix),
		}
		const inv255 = 1.0 / 255.0
		for y := range h {
			sy := y + bounds.Min.Y
			dstOff := y * w
			for x := range w {
				sx := x + bounds.Min.X
				yi := img.YOffset(sx, sy)
				ci := img.COffset(sx, sy)
				rr, gg, bb := color.YCbCrToRGB(img.Y[yi], img.Cb[ci], img.Cr[ci])
				intPlanes[0][dstOff+x] = int32(rr)
				intPlanes[1][dstOff+x] = int32(gg)
				intPlanes[2][dstOff+x] = int32(bb)
				planes[0][dstOff+x] = float32(rr) * inv255
				planes[1][dstOff+x] = float32(gg) * inv255
				planes[2][dstOff+x] = float32(bb) * inv255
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
	default:
		hasAlpha := false
		planes := [][]float32{
			make([]float32, nPix),
			make([]float32, nPix),
			make([]float32, nPix),
			make([]float32, nPix),
		}
		intPlanes := [][]int32{
			make([]int32, nPix),
			make([]int32, nPix),
			make([]int32, nPix),
			make([]int32, nPix),
		}
		const inv65535 = 1.0 / 65535.0
		for y := range h {
			dstOff := y * w
			for x := range w {
				c := color.NRGBA64Model.Convert(m.At(bounds.Min.X+x, bounds.Min.Y+y)).(color.NRGBA64)
				if c.A != 0xffff {
					hasAlpha = true
				}
				intPlanes[0][dstOff+x] = int32(c.R)
				intPlanes[1][dstOff+x] = int32(c.G)
				intPlanes[2][dstOff+x] = int32(c.B)
				intPlanes[3][dstOff+x] = int32(c.A)
				planes[0][dstOff+x] = float32(c.R) * inv65535
				planes[1][dstOff+x] = float32(c.G) * inv65535
				planes[2][dstOff+x] = float32(c.B) * inv65535
				planes[3][dstOff+x] = float32(c.A) * inv65535
			}
		}
		is8Bit := true
		for c := range 4 {
			for i := range nPix {
				v := intPlanes[c][i]
				if (v >> 8) != (v & 0xff) {
					is8Bit = false
					break
				}
			}
			if !is8Bit {
				break
			}
		}
		bps := uint32(16)
		if is8Bit {
			bps = 8
			for c := range 4 {
				for i := range nPix {
					intPlanes[c][i] >>= 8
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
			planes = planes[:3]
			intPlanes = intPlanes[:3]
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

// rasterFromRGBA8 从8位交织RGBA或NRGBA字节缓冲构建高精度Raster
// 入参: w 裁剪宽度, h 裁剪高度, bounds 目标边界, rect 源缓冲矩形, stride 源行步长, pix 源字节缓冲, hasAlpha 是否保留Alpha通道, premul 是否为预乘Alpha
// 返回: *Raster 构建完成的光栅对象
func rasterFromRGBA8(w, h int, bounds, rect image.Rectangle, stride int, pix []byte, hasAlpha, premul bool) *Raster {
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
	planes := make([][]float32, ch)
	intPlanes := make([][]int32, ch)
	for i := range ch {
		planes[i] = make([]float32, nPix)
		intPlanes[i] = make([]int32, nPix)
	}
	const inv255 = 1.0 / 255.0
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

// rasterFromRGBA16 从16位大端交织RGBA64或NRGBA64字节缓冲构建高精度Raster
// 入参: w 裁剪宽度, h 裁剪高度, bounds 目标边界, rect 源缓冲矩形, stride 源行步长, pix 源字节缓冲, hasAlpha 是否保留Alpha通道, premul 是否为预乘Alpha
// 返回: *Raster 构建完成的光栅对象
func rasterFromRGBA16(w, h int, bounds, rect image.Rectangle, stride int, pix []byte, hasAlpha, premul bool) *Raster {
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
	planes := make([][]float32, ch)
	intPlanes := make([][]int32, ch)
	for i := range ch {
		planes[i] = make([]float32, nPix)
		intPlanes[i] = make([]int32, nPix)
	}
	const inv65535 = 1.0 / 65535.0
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
	if math.IsNaN(float64(v)) || v <= 0 {
		return 0
	}
	if v >= 1 {
		return 255
	}
	return uint8(v*255.0 + 0.5)
}

// floatToUint16 将单位区间浮点样本裁剪并四舍五入量化为16位无符号整数
// 入参: v 浮点样本值
// 返回: uint16 量化后的16位像素值
func floatToUint16(v float32) uint16 {
	if math.IsNaN(float64(v)) || v <= 0 {
		return 0
	}
	if v >= 1 {
		return 65535
	}
	return uint16(v*65535.0 + 0.5)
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
