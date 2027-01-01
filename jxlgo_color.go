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
	"bytes"
	"context"
	"crypto/md5"
	"encoding/binary"
	"image"
	"math"
	"math/bits"
	"runtime"
	"sync"
	"sync/atomic"
)

// hlgA等常量定义ITU-R BT.2100 HLG传递函数、ScaledXYB缩放参数及分段多项式幂函数查找表参数
const (
	hlgA              = 0.17883277
	hlgB              = 1.0 - 4.0*hlgA
	hlgC              = 0.559910729529562
	scaledXYBOffX     = 0.015386134
	scaledXYBOffY     = 0.0
	scaledXYBOffB     = 0.27770459
	scaledXYBMulX     = 22.995788804
	scaledXYBMulY     = 1.183000077
	scaledXYBMulB     = 1.502141333
	invScaledXYBMulX  = 1.0 / scaledXYBMulX
	invScaledXYBMulY  = 1.0 / scaledXYBMulY
	invScaledXYBMulB  = 1.0 / scaledXYBMulB
	powLUTBits        = 9
	powLUTSize        = 1 << powLUTBits
	powLUTMask        = powLUTSize - 1
	powLUTFracShift   = 52 - powLUTBits
	powLUTFracMask    = (uint64(1) << powLUTFracShift) - 1
	powLUTFracScale   = 1.0 / float64(uint64(1)<<powLUTFracShift)
	powLUTExpMin      = 1023 - 24
	powLUTExpMax      = 1023 + 39
	powLUTExpCount    = powLUTExpMax - powLUTExpMin + 1
	pow32LUTBits      = 8
	pow32LUTSize      = 1 << pow32LUTBits
	pow32LUTMask      = pow32LUTSize - 1
	pow32LUTFracShift = 23 - pow32LUTBits
	pow32LUTFracMask  = (uint32(1) << pow32LUTFracShift) - 1
	pow32LUTFracScale = float32(1.0 / float64(uint32(1)<<pow32LUTFracShift))
	pow32ExpMin       = 127 - 24
	pow32ExpMax       = 127 + 39
	pow32ExpCount     = pow32ExpMax - pow32ExpMin + 1
)

// forwardOpsinMatrix等变量保存预计算的标准色彩变换矩阵与按需懒初始化的传递函数查找表缓存
var (
	forwardOpsinMatrix = func() mat3 {
		var m mat3
		for i := range 9 {
			m[i] = float64(defaultOpsinInverseMatrix.Matrix[i])
		}
		inv, _ := mat3Inv(m)
		return inv
	}()
	bradfordMat = mat3{
		0.8951, 0.2664, -0.1614,
		-0.7502, 1.7135, 0.0367,
		0.0389, -0.0685, 1.0296,
	}
	invBradfordMat = func() mat3 {
		inv, _ := mat3Inv(bradfordMat)
		return inv
	}()
	srgbToXYZMat = func() mat3 {
		m, _ := rgbToXYZMatrix(defaultColorEncoding(false))
		return m
	}()
	xyzD50ToSRGBMat = func() mat3 {
		d65X, d65Y, d65Z := xyToXYZ(whitePointXY(defaultColorEncoding(false)))
		adapt := bradfordAdaptXYZ(d65X, d65Y, d65Z, iccD50WhiteXYZ[0], iccD50WhiteXYZ[1], iccD50WhiteXYZ[2])
		inv, _ := mat3Inv(mat3Mul(adapt, srgbToXYZMat))
		return inv
	}()
	srgbOETFOnce  sync.Once
	srgbOETFTab   *powPolyTable
	srgbEOTFOnce  sync.Once
	srgbEOTFTab   *powPolyTable
	bt709OETFOnce sync.Once
	bt709OETFTab  *powPolyTable
)

// fastLogExpOnce与fastLogExpTab控制双精度256桶对数与指数只读查找表的懒初始化
var (
	fastLogExpOnce sync.Once
	fastLogExpTab  *fastLogExpTable
)

// powPolyTable 保存按IEEE-754指数与尾数分段的双精度与单精度二次多项式幂函数查找表
type powPolyTable struct {
	expScale   [powLUTExpCount]float64
	poly       [powLUTSize][3]float64
	expScale32 [pow32ExpCount]float32
	poly32     [pow32LUTSize][3]float32
}

// mat3 表示按行优先存储的3x3双精度浮点矩阵
type mat3 [9]float64

// iccCurve 表示解析后的ICC色调响应曲线（线性、纯伽马、查找表或参数曲线）
type iccCurve struct {
	kind     uint8
	gamma    float64
	lut      []float64
	funcType uint16
	params   [7]float64
}

// iccMatrixTRC 表示解析后的ICC Matrix-TRC色彩配置文件变换参数
type iccMatrixTRC struct {
	isGray    bool
	iccToSRGB mat3
	trc       [3]iccCurve
}

// fastLogExpTable 保存双精度快速对数与指数查表所需的固定256桶只读表
type fastLogExpTable struct {
	invC    [256]float64
	log2C   [256]float64
	exp2Tab [256]float64
}

// ParseGainMapMetadata 解析ISO/IEC 21496-1二进制HDR增益图元数据载荷
// 入参: raw 增益图元数据原始字节切片
// 返回: GainMapMetadata 解析得到的增益图元数据参数, error 格式或版本错误
func ParseGainMapMetadata(raw []byte) (GainMapMetadata, error) {
	var meta GainMapMetadata
	if len(raw) < 20 {
		return meta, formatErr("gainmap", "truncated gain map metadata")
	}
	minVer := binary.BigEndian.Uint16(raw[0:2])
	if minVer != 0 {
		return meta, unsupportedErr("gainmap", "unsupported gain map metadata version")
	}
	meta.MinimumVersion = minVer
	meta.Version = binary.BigEndian.Uint16(raw[2:4])
	flags := raw[4]
	if meta.Version == 0 && flags&0x33 != 0 {
		return meta, formatErr("gainmap", "non-zero reserved flags in gain map metadata")
	}
	meta.MultiChannel = flags&0x80 != 0
	meta.UseBaseColorSpace = flags&0x40 != 0
	useCommonDen := flags&0x08 != 0
	meta.UseCommonDenominator = useCommonDen
	meta.BackwardDirection = flags&0x04 != 0
	pos := 5
	var commonDen uint32
	if useCommonDen {
		commonDen = binary.BigEndian.Uint32(raw[pos : pos+4])
		pos += 4
		if commonDen == 0 {
			return meta, formatErr("gainmap", "zero gain map denominator")
		}
	}
	readURat := func() (float64, error) {
		if useCommonDen {
			if pos+4 > len(raw) {
				return 0, formatErr("gainmap", "truncated gain map metadata")
			}
			num := binary.BigEndian.Uint32(raw[pos : pos+4])
			pos += 4
			return float64(num) / float64(commonDen), nil
		}
		if pos+8 > len(raw) {
			return 0, formatErr("gainmap", "truncated gain map metadata")
		}
		num := binary.BigEndian.Uint32(raw[pos : pos+4])
		den := binary.BigEndian.Uint32(raw[pos+4 : pos+8])
		pos += 8
		if den == 0 {
			return 0, formatErr("gainmap", "zero gain map denominator")
		}
		return float64(num) / float64(den), nil
	}
	readSRat := func() (float64, error) {
		if useCommonDen {
			if pos+4 > len(raw) {
				return 0, formatErr("gainmap", "truncated gain map metadata")
			}
			num := int32(binary.BigEndian.Uint32(raw[pos : pos+4]))
			pos += 4
			return float64(num) / float64(commonDen), nil
		}
		if pos+8 > len(raw) {
			return 0, formatErr("gainmap", "truncated gain map metadata")
		}
		num := int32(binary.BigEndian.Uint32(raw[pos : pos+4]))
		den := binary.BigEndian.Uint32(raw[pos+4 : pos+8])
		pos += 8
		if den == 0 {
			return 0, formatErr("gainmap", "zero gain map denominator")
		}
		return float64(num) / float64(den), nil
	}
	var err error
	if meta.BaseHDRHeadroom, err = readURat(); err != nil {
		return meta, err
	}
	if meta.AltHDRHeadroom, err = readURat(); err != nil {
		return meta, err
	}
	nCh := 1
	if meta.MultiChannel {
		nCh = 3
	}
	for c := range nCh {
		if meta.GainMapMin[c], err = readSRat(); err != nil {
			return meta, err
		}
		if meta.GainMapMax[c], err = readSRat(); err != nil {
			return meta, err
		}
		if meta.GainMapMin[c] > meta.GainMapMax[c] {
			return meta, formatErr("gainmap", "gain map min exceeds max")
		}
		if meta.Gamma[c], err = readURat(); err != nil {
			return meta, err
		}
		if meta.Gamma[c] <= 0 {
			return meta, formatErr("gainmap", "non-positive gain map gamma")
		}
		if meta.BaseOffset[c], err = readSRat(); err != nil {
			return meta, err
		}
		if meta.AltOffset[c], err = readSRat(); err != nil {
			return meta, err
		}
	}
	if !meta.MultiChannel {
		for c := 1; c < 3; c++ {
			meta.GainMapMin[c] = meta.GainMapMin[0]
			meta.GainMapMax[c] = meta.GainMapMax[0]
			meta.Gamma[c] = meta.Gamma[0]
			meta.BaseOffset[c] = meta.BaseOffset[0]
			meta.AltOffset[c] = meta.AltOffset[0]
		}
	}
	if meta.Version == 0 && pos != len(raw) {
		return meta, formatErr("gainmap", "trailing bytes in gain map metadata")
	}
	return meta, nil
}

// EncodeGainMapMetadata 将GainMapMetadata序列化为ISO/IEC 21496-1二进制元数据载荷
// 入参: meta 待序列化的增益图元数据参数
// 返回: []byte ISO/IEC 21496-1二进制元数据字节切片, error 版本或参数非法时返回错误
func EncodeGainMapMetadata(meta GainMapMetadata) ([]byte, error) {
	if meta.MinimumVersion != 0 {
		return nil, unsupportedErr("gainmap", "unsupported gain map metadata version")
	}
	if meta.BaseHDRHeadroom < 0 || meta.AltHDRHeadroom < 0 || math.IsNaN(meta.BaseHDRHeadroom) || math.IsNaN(meta.AltHDRHeadroom) || math.IsInf(meta.BaseHDRHeadroom, 0) || math.IsInf(meta.AltHDRHeadroom, 0) {
		return nil, formatErr("gainmap", "invalid gain map headroom")
	}
	nCh := 1
	if meta.MultiChannel {
		nCh = 3
	}
	for c := range nCh {
		if math.IsNaN(meta.GainMapMin[c]) || math.IsNaN(meta.GainMapMax[c]) || math.IsNaN(meta.Gamma[c]) || math.IsNaN(meta.BaseOffset[c]) || math.IsNaN(meta.AltOffset[c]) ||
			math.IsInf(meta.GainMapMin[c], 0) || math.IsInf(meta.GainMapMax[c], 0) || math.IsInf(meta.BaseOffset[c], 0) || math.IsInf(meta.AltOffset[c], 0) {
			return nil, formatErr("gainmap", "invalid non-finite value in gain map metadata")
		}
		if meta.GainMapMin[c] > meta.GainMapMax[c] {
			return nil, formatErr("gainmap", "gain map min exceeds max")
		}
		if meta.Gamma[c] <= 0 || math.IsInf(meta.Gamma[c], 0) {
			return nil, formatErr("gainmap", "non-positive gain map gamma")
		}
	}
	var flags byte
	if meta.MultiChannel {
		flags |= 0x80
	}
	if meta.UseBaseColorSpace {
		flags |= 0x40
	}
	if meta.UseCommonDenominator {
		flags |= 0x08
	}
	if meta.BackwardDirection {
		flags |= 0x04
	}
	chooseDen := func(v float64, signed bool) uint32 {
		absV := math.Abs(v)
		maxNum := float64(math.MaxUint32)
		if signed {
			maxNum = float64(math.MaxInt32)
		}
		den := uint32(1 << 20)
		if absV > 0 && absV*float64(den) < 1.0 {
			den = math.MaxUint32
		}
		for den > 1 && absV*float64(den) > maxNum-1.0 {
			den >>= 1
		}
		return den
	}
	var commonDen uint32
	if meta.UseCommonDenominator {
		commonDen = math.MaxUint32
		needHigh := false
		checkVal := func(v float64, signed bool) {
			absV := math.Abs(v)
			if absV == 0 {
				return
			}
			maxNum := float64(math.MaxUint32)
			if signed {
				maxNum = float64(math.MaxInt32)
			}
			if absV*float64(uint32(1<<20)) < 1.0 {
				needHigh = true
			}
			for commonDen > 1 && absV*float64(commonDen) > maxNum-1.0 {
				commonDen >>= 1
			}
		}
		checkVal(meta.BaseHDRHeadroom, false)
		checkVal(meta.AltHDRHeadroom, false)
		for c := range nCh {
			checkVal(meta.GainMapMin[c], true)
			checkVal(meta.GainMapMax[c], true)
			checkVal(meta.Gamma[c], false)
			checkVal(meta.BaseOffset[c], true)
			checkVal(meta.AltOffset[c], true)
		}
		if !needHigh && commonDen > uint32(1<<20) {
			commonDen = uint32(1 << 20)
		}
	}
	out := make([]byte, 0, 5+16+40*nCh)
	out = binary.BigEndian.AppendUint16(out, meta.MinimumVersion)
	out = binary.BigEndian.AppendUint16(out, meta.Version)
	out = append(out, flags)
	if meta.UseCommonDenominator {
		out = binary.BigEndian.AppendUint32(out, commonDen)
	}
	appendURat := func(v float64, mustPositive bool) error {
		d := commonDen
		if !meta.UseCommonDenominator {
			d = chooseDen(v, false)
		}
		n := math.Round(v * float64(d))
		if mustPositive && n < 1 {
			return formatErr("gainmap", "positive gain map value underflows to zero")
		}
		if n < 0 || n > float64(math.MaxUint32) {
			return formatErr("gainmap", "unsigned gain map value out of range")
		}
		out = binary.BigEndian.AppendUint32(out, uint32(n))
		if !meta.UseCommonDenominator {
			out = binary.BigEndian.AppendUint32(out, d)
		}
		return nil
	}
	appendSRat := func(v float64) error {
		d := commonDen
		if !meta.UseCommonDenominator {
			d = chooseDen(v, true)
		}
		n := math.Round(v * float64(d))
		if n < float64(math.MinInt32) || n > float64(math.MaxInt32) {
			return formatErr("gainmap", "signed gain map value out of range")
		}
		out = binary.BigEndian.AppendUint32(out, uint32(int32(n)))
		if !meta.UseCommonDenominator {
			out = binary.BigEndian.AppendUint32(out, d)
		}
		return nil
	}
	if err := appendURat(meta.BaseHDRHeadroom, false); err != nil {
		return nil, err
	}
	if err := appendURat(meta.AltHDRHeadroom, false); err != nil {
		return nil, err
	}
	for c := range nCh {
		if err := appendSRat(meta.GainMapMin[c]); err != nil {
			return nil, err
		}
		if err := appendSRat(meta.GainMapMax[c]); err != nil {
			return nil, err
		}
		if err := appendURat(meta.Gamma[c], true); err != nil {
			return nil, err
		}
		if err := appendSRat(meta.BaseOffset[c]); err != nil {
			return nil, err
		}
		if err := appendSRat(meta.AltOffset[c]); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// ApplyGainMap 按ISO/IEC 21496-1规范将基础图像与增益图合成输出指定显示Headroom（log2峰值比）对应的线性光光栅
// 入参: base 基础图像光栅, gainMap 增益图光栅, meta 解析后的增益图元数据, displayHeadroom 目标显示对数动态范围余量（0表示基础SDR）
// 返回: *Raster 合成后的32位浮点线性光光栅图像, error 参数或尺寸错误
func ApplyGainMap(base, gainMap *Raster, meta GainMapMetadata, displayHeadroom float64) (*Raster, error) {
	return ApplyGainMapWithOptions(context.Background(), base, gainMap, meta, displayHeadroom, nil)
}

// ApplyGainMapWithOptions 在Context、Limits与可选外部CMS控制下按ISO/IEC 21496-1规范合成目标Headroom线性光光栅
// 入参: ctx 用于取消控制的Context, base 基础图像光栅, gainMap 增益图光栅, meta 解析后的增益图元数据, displayHeadroom 目标显示对数动态范围余量, opts 可选替代色彩、CMS与资源上限配置
// 返回: *Raster 合成后的32位浮点线性光光栅图像, error 取消、超限或参数错误
func ApplyGainMapWithOptions(ctx context.Context, base, gainMap *Raster, meta GainMapMetadata, displayHeadroom float64, opts *GainMapApplyOptions) (*Raster, error) {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	var o GainMapApplyOptions
	if opts != nil {
		o = *opts
	}
	altCE := o.AltColorEncoding
	altICC := o.AltICC
	if base == nil || gainMap == nil || base.Width <= 0 || base.Height <= 0 || gainMap.Width <= 0 || gainMap.Height <= 0 {
		return nil, formatErr("gainmap", "invalid base or gain map raster")
	}
	w, h := base.Width, base.Height
	gw, gh := gainMap.Width, gainMap.Height
	if err := checkLimitsPixels(o.Limits, uint64(w), uint64(h)); err != nil {
		return nil, err
	}
	if err := checkLimitsMemory(o.Limits, uint64(w)*uint64(h)*4*6, "gain map synthesis buffers"); err != nil {
		return nil, err
	}
	maxIntU := uint(int(^uint(0) >> 1))
	hiB, nPixU := bits.Mul(uint(w), uint(h))
	hiG, gmPixU := bits.Mul(uint(gw), uint(gh))
	if hiB != 0 || nPixU > maxIntU || hiG != 0 || gmPixU > maxIntU {
		return nil, formatErr("gainmap", "raster dimensions overflow")
	}
	nPix := int(nPixU)
	gmPix := int(gmPixU)
	basePlanes := base.floatPlanes(nPix)
	gmPlanes := gainMap.floatPlanes(gmPix)
	if (base.ColorChannels != 1 && base.ColorChannels != 3) || len(basePlanes) < base.ColorChannels || len(gmPlanes) < 1 {
		return nil, formatErr("gainmap", "missing raster planes")
	}
	for c := range base.ColorChannels {
		if len(basePlanes[c]) < nPix {
			return nil, formatErr("gainmap", "truncated base raster planes")
		}
	}
	gmNeedCh := 1
	if meta.MultiChannel {
		if len(gmPlanes) < 3 {
			return nil, formatErr("gainmap", "multichannel gain map requires at least 3 channels")
		}
		gmNeedCh = 3
	}
	for c := range gmNeedCh {
		if len(gmPlanes[c]) < gmPix {
			return nil, formatErr("gainmap", "truncated gain map planes")
		}
	}
	if math.IsNaN(displayHeadroom) || math.IsInf(displayHeadroom, 0) || displayHeadroom < 0 {
		return nil, formatErr("gainmap", "invalid display headroom")
	}
	var weight float64
	if meta.AltHDRHeadroom != meta.BaseHDRHeadroom {
		weight = clamp01((displayHeadroom - meta.BaseHDRHeadroom) / (meta.AltHDRHeadroom - meta.BaseHDRHeadroom))
	}
	r := make([]float32, nPix)
	g := make([]float32, nPix)
	b := make([]float32, nPix)
	if base.ColorChannels == 1 {
		copy(r, basePlanes[0][:nPix])
		copy(g, basePlanes[0][:nPix])
		copy(b, basePlanes[0][:nPix])
	} else {
		copy(r, basePlanes[0][:nPix])
		copy(g, basePlanes[1][:nPix])
		copy(b, basePlanes[2][:nPix])
	}
	var premulAlpha []float32
	for e, ec := range base.ExtraChannels {
		if ec.Type == ExtraChannelAlpha && ec.AlphaAssociated && base.ColorChannels+e < len(basePlanes) && len(basePlanes[base.ColorChannels+e]) >= nPix {
			premulAlpha = basePlanes[base.ColorChannels+e][:nPix]
			break
		}
	}
	if premulAlpha != nil {
		parallelRangeColor(nPix, 0, func(s, e int) {
			for i := s; i < e; i++ {
				a := premulAlpha[i]
				if a > 1e-6 {
					r[i] /= a
					g[i] /= a
					b[i] /= a
				} else {
					r[i], g[i], b[i] = 0, 0, 0
				}
			}
		})
	}
	baseNits := float32(255.0)
	baseScale := float32(1.0)
	if isHDRTransfer(base.ColorEncoding) && base.ColorEncoding.TransferFunction == TransferHLG {
		hlgNits := base.ToneMapping.IntensityTarget
		if hlgNits <= 0 {
			if meta.BaseHDRHeadroom > 0 {
				hlgNits = float32(255.0 * math.Exp2(meta.BaseHDRHeadroom))
			} else {
				hlgNits = 1000.0
			}
		}
		baseNits = hlgNits
		baseScale = hlgNits / 255.0
	} else if !base.ColorEncoding.WantICC && !base.ColorEncoding.HaveGamma && base.ColorEncoding.TransferFunction == TransferLinear && base.ToneMapping.IntensityTarget > 255.0 {
		baseNits = base.ToneMapping.IntensityTarget
		baseScale = baseNits / 255.0
	}
	workCE := base.ColorEncoding
	var baseMTRC *iccMatrixTRC
	baseInLinearSRGB := false
	droppedBlack := false
	if base.ColorEncoding.ColorSpace == ColorSpaceXYB {
		oim := base.OpsinInverseMatrix
		if oim == (OpsinInverseMatrix{}) {
			oim = defaultOpsinInverseMatrix
		}
		xybNits := base.ToneMapping.IntensityTarget
		if xybNits <= 0 {
			xybNits = 255.0
		}
		unscaleXYBPlanes(r, g, b)
		xybToLinearSRGB(r, g, b, oim, xybNits)
		if xybNits != 255.0 {
			sc := xybNits / 255.0
			parallelRangeColor(nPix, 0, func(s, e int) {
				for i := s; i < e; i++ {
					r[i] *= sc
					g[i] *= sc
					b[i] *= sc
				}
			})
		}
		workCE = defaultColorEncoding(false)
		baseInLinearSRGB = true
	} else {
		if base.ColorEncoding.WantICC && o.CMS == nil && parseICCCICPOnly(base.ICCProfile, base.ColorEncoding.RenderingIntent) == nil {
			baseMTRC = parseICCMatrixTRC(base.ICCProfile)
		}
		if baseMTRC != nil {
			if baseMTRC.isGray || base.ColorChannels == 1 {
				for i := range nPix {
					lv := float32(baseMTRC.trc[0].toLinear(float64(r[i])))
					r[i], g[i], b[i] = lv, lv, lv
				}
			} else {
				for i := range nPix {
					r[i] = float32(baseMTRC.trc[0].toLinear(float64(r[i])))
					g[i] = float32(baseMTRC.trc[1].toLinear(float64(g[i])))
					b[i] = float32(baseMTRC.trc[2].toLinear(float64(b[i])))
				}
			}
		} else if base.ColorEncoding.WantICC && len(base.ICCProfile) > 0 {
			baseProf, err := parseICCProfileWithOptions(ctx, base.ICCProfile, o.Limits, iccLoadA2B)
			if err != nil {
				return nil, err
			}
			if o.CMS == nil && baseProf != nil && baseProf.hasCICP && (isHDRTransfer(baseProf.cicpCE) || (baseProf.mtrc == nil && pickICCLUT(baseProf.a2b, baseProf.intent) == nil)) {
				cicpCE := baseProf.cicpCE
				cicpNits := float32(255.0)
				cicpScale := float32(1.0)
				if cicpCE.TransferFunction == TransferHLG {
					hlgNits := base.ToneMapping.IntensityTarget
					if hlgNits <= 0 {
						if meta.BaseHDRHeadroom > 0 {
							hlgNits = float32(255.0 * math.Exp2(meta.BaseHDRHeadroom))
						} else {
							hlgNits = 1000.0
						}
					}
					cicpNits = hlgNits
					cicpScale = hlgNits / 255.0
				} else if cicpCE.TransferFunction == TransferLinear && base.ToneMapping.IntensityTarget > 255.0 {
					cicpNits = base.ToneMapping.IntensityTarget
					cicpScale = cicpNits / 255.0
				}
				applyTransferEOTF(r, g, b, cicpCE, cicpNits)
				if cicpScale != 1.0 {
					parallelRangeColor(nPix, 0, func(s, e int) {
						for i := s; i < e; i++ {
							r[i] *= cicpScale
							g[i] *= cicpScale
							b[i] *= cicpScale
						}
					})
				}
				workCE = cicpCE
			} else {
				linSRGB := defaultColorEncoding(false)
				linSRGB.TransferFunction = TransferLinear
				cmsSrc := basePlanes
				if premulAlpha != nil {
					cmsSrc = make([][]float32, len(basePlanes))
					copy(cmsSrc, basePlanes)
					if base.ColorChannels == 1 {
						cmsSrc[0] = r
					} else {
						cmsSrc[0], cmsSrc[1], cmsSrc[2] = r, g, b
					}
					for e, ec := range base.ExtraChannels {
						if ec.Type == ExtraChannelBlack && base.ColorChannels+e < len(basePlanes) && len(basePlanes[base.ColorChannels+e]) >= nPix {
							bk := append([]float32(nil), basePlanes[base.ColorChannels+e][:nPix]...)
							for i := range nPix {
								if a := premulAlpha[i]; a > 1e-6 {
									bk[i] /= a
								} else {
									bk[i] = 0
								}
							}
							cmsSrc[base.ColorChannels+e] = bk
						}
					}
				}
				cmsIn, blackIdx := prepareCMYKPlanesForCMS(cmsSrc, base.ExtraChannels, base.ColorChannels, base.ICCProfile)
				cmsSrcNits := baseNits
				if baseProf != nil && baseProf.hasCICP {
					if baseProf.cicpCE.TransferFunction == TransferHLG {
						hlgNits := base.ToneMapping.IntensityTarget
						if hlgNits <= 0 {
							if meta.BaseHDRHeadroom > 0 {
								hlgNits = float32(255.0 * math.Exp2(meta.BaseHDRHeadroom))
							} else {
								hlgNits = 1000.0
							}
						}
						cmsSrcNits = hlgNits
					} else if baseProf.cicpCE.TransferFunction == TransferLinear && base.ToneMapping.IntensityTarget > 255.0 {
						cmsSrcNits = base.ToneMapping.IntensityTarget
					}
				}
				var conv [][]float32
				var cmsOK bool
				if o.CMS != nil {
					res, cerr := o.CMS.Transform(ctx, CMSTransformRequest{
						SrcColorEncoding:   base.ColorEncoding,
						SrcICC:             base.ICCProfile,
						DstColorEncoding:   linSRGB,
						Planes:             cmsIn,
						NumColor:           base.ColorChannels,
						SrcNits:            cmsSrcNits,
						DstNits:            255.0,
						OpsinInverseMatrix: defaultOpsinInverseMatrix,
					})
					if cerr != nil {
						return nil, cerr
					}
					if len(res) >= 3 {
						conv, cmsOK = res, true
					}
				} else {
					res, ok, cerr := (builtinCMS{}).transformWithProfilesCtx(ctx, base.ColorEncoding, baseProf, linSRGB, nil, cmsIn, base.ColorChannels, cmsSrcNits, 255.0, defaultOpsinInverseMatrix)
					if cerr != nil {
						return nil, cerr
					}
					if ok && len(res) >= 3 {
						conv, cmsOK = res, true
					}
				}
				if cmsOK {
					copy(r, conv[0])
					copy(g, conv[1])
					copy(b, conv[2])
					workCE = linSRGB
					baseInLinearSRGB = true
					if blackIdx >= 0 || (baseProf != nil && baseProf.colorSpace == "CMYK") {
						droppedBlack = true
					}
				} else {
					applyTransferEOTF(r, g, b, base.ColorEncoding, baseNits)
				}
			}
		} else {
			applyTransferEOTF(r, g, b, base.ColorEncoding, baseNits)
			if baseScale != 1.0 {
				parallelRangeColor(nPix, 0, func(s, e int) {
					for i := s; i < e; i++ {
						r[i] *= baseScale
						g[i] *= baseScale
						b[i] *= baseScale
					}
				})
			}
		}
	}
	if !meta.UseBaseColorSpace && (altCE != nil || len(altICC) > 0) {
		var altMTRC *iccMatrixTRC
		var altInvM mat3
		var altCICPCE ColorEncoding
		useAltICC := false
		useAltCICP := false
		useAltLinearSRGB := false
		if len(altICC) > 0 {
			var mtrc *iccMatrixTRC
			if parseICCCICPOnly(altICC, IntentRelative) == nil {
				mtrc = parseICCMatrixTRC(altICC)
			}
			var fullProf *iccProfileParsed
			if mtrc != nil && !mtrc.isGray {
				if invM, ok := mat3Inv(mtrc.iccToSRGB); ok {
					altMTRC = mtrc
					altInvM = invM
					useAltICC = true
				}
			}
			if !useAltICC {
				var perr error
				fullProf, perr = parseICCProfileWithOptions(ctx, altICC, o.Limits, iccLoadA2B)
				if perr != nil {
					return nil, perr
				}
				if fullProf != nil && fullProf.hasCICP {
					altCICPCE = fullProf.cicpCE
					useAltCICP = true
				} else if fullProf != nil && fullProf.mtrc != nil && !fullProf.mtrc.isGray {
					if invM, ok := mat3Inv(fullProf.mtrc.iccToSRGB); ok {
						altMTRC = fullProf.mtrc
						altInvM = invM
						useAltICC = true
					}
				}
			}
			if !useAltICC && !useAltCICP && fullProf != nil {
				if fullProf.colorSpace == "RGB " {
					primIn := [][]float32{
						{1, 0, 0, 0, 1},
						{0, 1, 0, 0, 1},
						{0, 0, 1, 0, 1},
					}
					var px, py, pz [5]float64
					if fullProf.toXYZD50(primIn, 3, IntentRelative, px[:], py[:], pz[:]) {
						blkOK := math.Abs(px[3]) < 0.05 && math.Abs(py[3]) < 0.05 && math.Abs(pz[3]) < 0.05
						addOK := py[4] > 0.5 && math.Abs(px[0]+px[1]+px[2]-px[4]) < 0.15 && math.Abs(py[0]+py[1]+py[2]-py[4]) < 0.15 && math.Abs(pz[0]+pz[1]+pz[2]-pz[4]) < 0.15
						if blkOK && addOK {
							mD50 := mat3{px[0], px[1], px[2], py[0], py[1], py[2], pz[0], pz[1], pz[2]}
							toSRGB := mat3Mul(xyzD50ToSRGBMat, mD50)
							if invM, ok := mat3Inv(toSRGB); ok {
								altMTRC = &iccMatrixTRC{iccToSRGB: toSRGB}
								altInvM = invM
								useAltICC = true
							}
						}
					}
				}
				if !useAltICC {
					useAltLinearSRGB = true
				}
			}
		}
		useAltCE := !useAltICC && !useAltCICP && !useAltLinearSRGB && altCE != nil && !altCE.WantICC
		if useAltICC || useAltCICP || useAltLinearSRGB || useAltCE {
			if !baseInLinearSRGB {
				if baseMTRC != nil && !baseMTRC.isGray && base.ColorChannels == 3 {
					applyMat3Planes(r[:nPix], g[:nPix], b[:nPix], baseMTRC.iccToSRGB)
				} else if !workCE.WantICC && base.ColorChannels == 3 {
					if m, need := linearSRGBToTargetMatrix(workCE); need {
						if invM, ok := mat3Inv(m); ok {
							applyMat3Planes(r[:nPix], g[:nPix], b[:nPix], invM)
						}
					}
				}
			}
			if useAltICC {
				applyMat3Planes(r[:nPix], g[:nPix], b[:nPix], altInvM)
				workCE = linearColorEncodingFromSRGBMatrix(altMTRC.iccToSRGB)
			} else if useAltCICP {
				if m, need := linearSRGBToTargetMatrix(altCICPCE); need {
					applyMat3Planes(r[:nPix], g[:nPix], b[:nPix], m)
				}
				workCE = altCICPCE
			} else if useAltLinearSRGB {
				linSRGB := defaultColorEncoding(false)
				linSRGB.TransferFunction = TransferLinear
				workCE = linSRGB
			} else {
				if m, need := linearSRGBToTargetMatrix(*altCE); need {
					applyMat3Planes(r[:nPix], g[:nPix], b[:nPix], m)
				}
				workCE = *altCE
			}
		}
	} else if baseMTRC != nil && !baseMTRC.isGray && !baseInLinearSRGB && base.ColorChannels == 3 {
		workCE = linearColorEncodingFromSRGBMatrix(baseMTRC.iccToSRGB)
	}
	if weight > 0 {
		signedWeight := weight
		if meta.BackwardDirection {
			signedWeight = -weight
		}
		tab := getFastLogExpTable()
		sameSize := gw == w && gh == h
		var x0Arr, x1Arr []int
		var txArr []float64
		if !sameSize {
			x0Arr = make([]int, w)
			x1Arr = make([]int, w)
			txArr = make([]float64, w)
			scaleX := float64(gw) / float64(w)
			for x := range w {
				fx := (float64(x)+0.5)*scaleX - 0.5
				ix0 := int(math.Floor(fx))
				txArr[x] = fx - float64(ix0)
				x1Arr[x] = min(gw-1, max(0, ix0+1))
				x0Arr[x] = min(gw-1, max(0, ix0))
			}
		}
		scaleY := float64(gh) / float64(h)
		var cancelErr atomic.Bool
		evalGain := func(baseV float32, gvRaw, invGamma, gMin, gSpan, bOff, aOff float64) float32 {
			gv := clamp01(gvRaw)
			gvPow := gv
			if invGamma != 1.0 {
				if gv > 0 && gv < 1 {
					gvPow = fastExp2F64(invGamma*fastLog2PosF64(gv, tab), tab)
				} else {
					gvPow = math.Pow(gv, invGamma)
				}
			}
			logBoost := gMin + gSpan*gvPow
			boost := fastExp2F64(logBoost*signedWeight, tab)
			val := (float64(baseV)+bOff)*boost - aOff
			if aOff == 0 || math.Abs(val) >= 1e-2*math.Abs(aOff) {
				if out, ok := f64ExactToF32(val, 0x10000); ok {
					return out
				}
			}
			if invGamma != 1.0 {
				gv = math.Pow(gv, invGamma)
			}
			return float32((float64(baseV)+bOff)*math.Exp2((gMin+gSpan*gv)*signedWeight) - aOff)
		}
		if !meta.MultiChannel {
			gmPlane := gmPlanes[0]
			invGamma := 1.0
			if meta.Gamma[0] > 0 {
				invGamma = 1.0 / meta.Gamma[0]
			}
			gMin := meta.GainMapMin[0]
			gSpan := meta.GainMapMax[0] - gMin
			bOff := meta.BaseOffset[0]
			aOff := meta.AltOffset[0]
			parallelRows(w, h, func(y0, y1 int) {
				for y := y0; y < y1; y++ {
					if y&63 == 0 {
						if cancelErr.Load() || ctx.Err() != nil {
							cancelErr.Store(true)
							return
						}
					}
					row := y * w
					if sameSize {
						gmRow := gmPlane[row : row+w]
						rRow := r[row : row+w]
						gRow := g[row : row+w]
						bRow := b[row : row+w]
						for x := range w {
							gvRaw := float64(gmRow[x])
							gv := clamp01(gvRaw)
							gvPow := gv
							if invGamma != 1.0 {
								if gv > 0 && gv < 1 {
									gvPow = fastExp2F64(invGamma*fastLog2PosF64(gv, tab), tab)
								} else {
									gvPow = math.Pow(gv, invGamma)
								}
							}
							boost := fastExp2F64((gMin+gSpan*gvPow)*signedWeight, tab)
							vr := (float64(rRow[x])+bOff)*boost - aOff
							vg := (float64(gRow[x])+bOff)*boost - aOff
							vb := (float64(bRow[x])+bOff)*boost - aOff
							rOut, rOK := f64ExactToF32(vr, 0x10000)
							gOut, gOK := f64ExactToF32(vg, 0x10000)
							bOut, bOK := f64ExactToF32(vb, 0x10000)
							if aOff != 0 {
								thr := 1e-2 * math.Abs(aOff)
								if math.Abs(vr) < thr {
									rOK = false
								}
								if math.Abs(vg) < thr {
									gOK = false
								}
								if math.Abs(vb) < thr {
									bOK = false
								}
							}
							if rOK && gOK && bOK {
								rRow[x], gRow[x], bRow[x] = rOut, gOut, bOut
								continue
							}
							gvExact := gv
							if invGamma != 1.0 {
								gvExact = math.Pow(gvExact, invGamma)
							}
							boostExact := math.Exp2((gMin + gSpan*gvExact) * signedWeight)
							if rOK {
								rRow[x] = rOut
							} else {
								rRow[x] = float32((float64(rRow[x])+bOff)*boostExact - aOff)
							}
							if gOK {
								gRow[x] = gOut
							} else {
								gRow[x] = float32((float64(gRow[x])+bOff)*boostExact - aOff)
							}
							if bOK {
								bRow[x] = bOut
							} else {
								bRow[x] = float32((float64(bRow[x])+bOff)*boostExact - aOff)
							}
						}
						continue
					}
					fy := (float64(y)+0.5)*scaleY - 0.5
					iy0 := int(math.Floor(fy))
					ty := fy - float64(iy0)
					iy1 := min(gh-1, max(0, iy0+1))
					iy0 = min(gh-1, max(0, iy0))
					gmRow0 := gmPlane[iy0*gw : (iy0+1)*gw]
					gmRow1 := gmPlane[iy1*gw : (iy1+1)*gw]
					rRow := r[row : row+w]
					gRow := g[row : row+w]
					bRow := b[row : row+w]
					oneMinusTY := 1.0 - ty
					for x := range w {
						ix0, ix1, tx := x0Arr[x], x1Arr[x], txArr[x]
						gvRaw := (float64(gmRow0[ix0])*(1.0-tx)+float64(gmRow0[ix1])*tx)*oneMinusTY + (float64(gmRow1[ix0])*(1.0-tx)+float64(gmRow1[ix1])*tx)*ty
						gv := clamp01(gvRaw)
						gvPow := gv
						if invGamma != 1.0 {
							if gv > 0 && gv < 1 {
								gvPow = fastExp2F64(invGamma*fastLog2PosF64(gv, tab), tab)
							} else {
								gvPow = math.Pow(gv, invGamma)
							}
						}
						boost := fastExp2F64((gMin+gSpan*gvPow)*signedWeight, tab)
						vr := (float64(rRow[x])+bOff)*boost - aOff
						vg := (float64(gRow[x])+bOff)*boost - aOff
						vb := (float64(bRow[x])+bOff)*boost - aOff
						rOut, rOK := f64ExactToF32(vr, 0x10000)
						gOut, gOK := f64ExactToF32(vg, 0x10000)
						bOut, bOK := f64ExactToF32(vb, 0x10000)
						if aOff != 0 {
							thr := 1e-2 * math.Abs(aOff)
							if math.Abs(vr) < thr {
								rOK = false
							}
							if math.Abs(vg) < thr {
								gOK = false
							}
							if math.Abs(vb) < thr {
								bOK = false
							}
						}
						if rOK && gOK && bOK {
							rRow[x], gRow[x], bRow[x] = rOut, gOut, bOut
							continue
						}
						gvExact := gv
						if invGamma != 1.0 {
							gvExact = math.Pow(gvExact, invGamma)
						}
						boostExact := math.Exp2((gMin + gSpan*gvExact) * signedWeight)
						if rOK {
							rRow[x] = rOut
						} else {
							rRow[x] = float32((float64(rRow[x])+bOff)*boostExact - aOff)
						}
						if gOK {
							gRow[x] = gOut
						} else {
							gRow[x] = float32((float64(gRow[x])+bOff)*boostExact - aOff)
						}
						if bOK {
							bRow[x] = bOut
						} else {
							bRow[x] = float32((float64(bRow[x])+bOff)*boostExact - aOff)
						}
					}
				}
			})
			if cancelErr.Load() {
				if err := ctx.Err(); err != nil {
					return nil, err
				}
			}
		} else {
			outColor := [3][]float32{r, g, b}
			var invGamma [3]float64
			var gMin, gSpan, bOff, aOff [3]float64
			for c := range 3 {
				invGamma[c] = 1.0
				if meta.Gamma[c] > 0 {
					invGamma[c] = 1.0 / meta.Gamma[c]
				}
				gMin[c] = meta.GainMapMin[c]
				gSpan[c] = meta.GainMapMax[c] - gMin[c]
				bOff[c] = meta.BaseOffset[c]
				aOff[c] = meta.AltOffset[c]
			}
			parallelRows(w, h, func(y0, y1 int) {
				for y := y0; y < y1; y++ {
					if y&63 == 0 {
						if cancelErr.Load() || ctx.Err() != nil {
							cancelErr.Store(true)
							return
						}
					}
					row := y * w
					if sameSize {
						for c := range 3 {
							gmRow := gmPlanes[c][row : row+w]
							dstRow := outColor[c][row : row+w]
							ig, mn, sp, bo, ao := invGamma[c], gMin[c], gSpan[c], bOff[c], aOff[c]
							for x := range w {
								dstRow[x] = evalGain(dstRow[x], float64(gmRow[x]), ig, mn, sp, bo, ao)
							}
						}
						continue
					}
					fy := (float64(y)+0.5)*scaleY - 0.5
					iy0 := int(math.Floor(fy))
					ty := fy - float64(iy0)
					iy1 := min(gh-1, max(0, iy0+1))
					iy0 = min(gh-1, max(0, iy0))
					oneMinusTY := 1.0 - ty
					for c := range 3 {
						gmRow0 := gmPlanes[c][iy0*gw : (iy0+1)*gw]
						gmRow1 := gmPlanes[c][iy1*gw : (iy1+1)*gw]
						dstRow := outColor[c][row : row+w]
						ig, mn, sp, bo, ao := invGamma[c], gMin[c], gSpan[c], bOff[c], aOff[c]
						for x := range w {
							ix0, ix1, tx := x0Arr[x], x1Arr[x], txArr[x]
							gvRaw := (float64(gmRow0[ix0])*(1.0-tx)+float64(gmRow0[ix1])*tx)*oneMinusTY + (float64(gmRow1[ix0])*(1.0-tx)+float64(gmRow1[ix1])*tx)*ty
							dstRow[x] = evalGain(dstRow[x], gvRaw, ig, mn, sp, bo, ao)
						}
					}
				}
			})
			if cancelErr.Load() {
				if err := ctx.Err(); err != nil {
					return nil, err
				}
			}
		}
	}
	if premulAlpha != nil {
		parallelRangeColor(nPix, 0, func(s, e int) {
			for i := s; i < e; i++ {
				a := premulAlpha[i]
				r[i] *= a
				g[i] *= a
				b[i] *= a
			}
		})
	}
	numColor := base.ColorChannels
	if numColor != 1 || meta.MultiChannel || (!meta.UseBaseColorSpace && workCE.ColorSpace != ColorSpaceGray) {
		numColor = 3
	}
	var outExtra []ExtraChannelInfo
	planes := make([][]float32, numColor, numColor+len(base.ExtraChannels))
	if numColor == 1 {
		planes[0] = r
	} else {
		planes[0], planes[1], planes[2] = r, g, b
	}
	for e, ec := range base.ExtraChannels {
		if droppedBlack && ec.Type == ExtraChannelBlack {
			continue
		}
		outExtra = append(outExtra, ec)
		var ep []float32
		if base.ColorChannels+e < len(basePlanes) {
			ep = append([]float32(nil), basePlanes[base.ColorChannels+e]...)
		}
		planes = append(planes, ep)
	}
	outCE := workCE
	outCE.WantICC = false
	outCE.HaveGamma = false
	outCE.TransferFunction = TransferLinear
	if numColor == 1 {
		outCE.ColorSpace = ColorSpaceGray
	} else if numColor == 3 && outCE.ColorSpace == ColorSpaceGray {
		outCE.ColorSpace = ColorSpaceRGB
		if outCE.Primaries == 0 {
			outCE.Primaries = PrimariesSRGB
		}
	}
	return &Raster{
		Width:         w,
		Height:        h,
		ColorChannels: numColor,
		BitDepth:      BitDepth{FloatSample: true, BitsPerSample: 32, ExpBits: 8},
		ColorEncoding: outCE,
		ToneMapping:   ToneMapping{IntensityTarget: 255.0},
		ExtraChannels: outExtra,
		Planes:        planes,
	}, nil
}

// BuildGainMap 从配对的SDR基础光栅与HDR目标光栅自动计算ISO/IEC 21496-1增益图元数据并编码内嵌JXL增益图
// 入参: ctx 用于取消控制的Context, sdr SDR基础光栅, hdr HDR目标光栅（尺寸须与sdr一致）, opts 增益图编码配置（nil使用默认值）
// 返回: *GainMap 完整可写入jhgm容器盒的增益图对象, error 参数无效或编码错误
func BuildGainMap(ctx context.Context, sdr, hdr *Raster, opts *GainMapEncodeOptions) (*GainMap, error) {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if sdr == nil || hdr == nil {
		return nil, formatErr("gainmap", "nil SDR or HDR raster")
	}
	if sdr.Width <= 0 || sdr.Height <= 0 || sdr.Width != hdr.Width || sdr.Height != hdr.Height {
		return nil, formatErr("gainmap", "SDR and HDR raster dimensions must match")
	}
	w, h := sdr.Width, sdr.Height
	var o GainMapEncodeOptions
	if opts != nil {
		o = *opts
	}
	if err := checkLimitsPixels(o.Limits, uint64(w), uint64(h)); err != nil {
		return nil, err
	}
	if err := checkLimitsMemory(o.Limits, uint64(w)*uint64(h)*4*12, "gain map build buffers"); err != nil {
		return nil, err
	}
	hiP, nPixU := bits.Mul(uint(w), uint(h))
	if hiP != 0 || nPixU > uint(int(^uint(0)>>1)) {
		return nil, formatErr("gainmap", "raster dimensions overflow")
	}
	nPix := int(nPixU)
	sdrPlanes := sdr.floatPlanes(nPix)
	hdrPlanes := hdr.floatPlanes(nPix)
	if (sdr.ColorChannels != 1 && sdr.ColorChannels != 3) || (hdr.ColorChannels != 1 && hdr.ColorChannels != 3) ||
		len(sdrPlanes) < sdr.ColorChannels || len(hdrPlanes) < hdr.ColorChannels {
		return nil, formatErr("gainmap", "incomplete raster color planes")
	}
	for c := range sdr.ColorChannels {
		if len(sdrPlanes[c]) < nPix {
			return nil, formatErr("gainmap", "truncated SDR raster planes")
		}
	}
	for c := range hdr.ColorChannels {
		if len(hdrPlanes[c]) < nPix {
			return nil, formatErr("gainmap", "truncated HDR raster planes")
		}
	}
	if o.BitDepth != 0 && (o.BitDepth < 8 || o.BitDepth > 16) {
		return nil, formatErr("gainmap", "gain map bit depth must be in [8, 16]")
	}
	if math.IsNaN(o.Gamma) || math.IsInf(o.Gamma, 0) ||
		math.IsNaN(o.BaseOffset) || math.IsInf(o.BaseOffset, 0) || o.BaseOffset < 0 ||
		math.IsNaN(o.AltOffset) || math.IsInf(o.AltOffset, 0) || o.AltOffset < 0 ||
		math.IsNaN(o.BaseHeadroom) || math.IsInf(o.BaseHeadroom, 0) ||
		math.IsNaN(o.AltHeadroom) || math.IsInf(o.AltHeadroom, 0) {
		return nil, formatErr("gainmap", "non-finite or negative gain map option")
	}
	if o.Gamma <= 0 {
		o.Gamma = 1.0
	}
	if o.BaseOffset == 0 {
		o.BaseOffset = 1.0 / 64.0
	}
	if o.AltOffset == 0 {
		o.AltOffset = 1.0 / 64.0
	}
	if o.Downsample < 1 {
		o.Downsample = 1
	}
	if o.Downsample > max(w, h) {
		o.Downsample = max(w, h)
	}
	linearize := func(r *Raster, rPlanes [][]float32) ([3][]float32, error) {
		if err := ctx.Err(); err != nil {
			return [3][]float32{}, err
		}
		var p [3][]float32
		for c := range 3 {
			srcC := min(c, r.ColorChannels-1)
			p[c] = make([]float32, nPix)
			copy(p[c], rPlanes[srcC][:nPix])
		}
		var pAlpha []float32
		for e, ec := range r.ExtraChannels {
			if ec.Type == ExtraChannelAlpha && ec.AlphaAssociated && r.ColorChannels+e < len(rPlanes) && len(rPlanes[r.ColorChannels+e]) >= nPix {
				pAlpha = rPlanes[r.ColorChannels+e][:nPix]
				break
			}
		}
		if pAlpha != nil {
			for i := range nPix {
				if a := pAlpha[i]; a > 1e-6 {
					p[0][i] /= a
					p[1][i] /= a
					p[2][i] /= a
				} else {
					p[0][i], p[1][i], p[2][i] = 0, 0, 0
				}
			}
		}
		if r.ColorEncoding.ColorSpace == ColorSpaceXYB {
			oim := r.OpsinInverseMatrix
			if oim == (OpsinInverseMatrix{}) {
				oim = defaultOpsinInverseMatrix
			}
			it := r.ToneMapping.IntensityTarget
			if it <= 0 {
				it = 255.0
			}
			unscaleXYBPlanes(p[0], p[1], p[2])
			xybToLinearSRGB(p[0], p[1], p[2], oim, it)
			if it != 255.0 {
				sc := it / 255.0
				for c := range 3 {
					for i := range nPix {
						p[c][i] *= sc
					}
				}
			}
		} else if r.ColorEncoding.WantICC {
			var mtrc *iccMatrixTRC
			if o.CMS == nil && parseICCCICPOnly(r.ICCProfile, r.ColorEncoding.RenderingIntent) == nil {
				mtrc = parseICCMatrixTRC(r.ICCProfile)
			}
			if mtrc != nil {
				for i := range nPix {
					if mtrc.isGray || r.ColorChannels == 1 {
						lv := float32(mtrc.trc[0].toLinear(float64(p[0][i])))
						p[0][i], p[1][i], p[2][i] = lv, lv, lv
					} else {
						lr := mtrc.trc[0].toLinear(float64(p[0][i]))
						lg := mtrc.trc[1].toLinear(float64(p[1][i]))
						lb := mtrc.trc[2].toLinear(float64(p[2][i]))
						sr, sg, sb := mat3Vec(mtrc.iccToSRGB, lr, lg, lb)
						p[0][i], p[1][i], p[2][i] = float32(sr), float32(sg), float32(sb)
					}
				}
			} else if len(r.ICCProfile) > 0 {
				linSRGB := defaultColorEncoding(false)
				linSRGB.TransferFunction = TransferLinear
				cmsSrc := rPlanes
				if pAlpha != nil {
					cmsSrc = make([][]float32, len(rPlanes))
					copy(cmsSrc, rPlanes)
					if r.ColorChannels == 1 {
						cmsSrc[0] = p[0]
					} else {
						cmsSrc[0], cmsSrc[1], cmsSrc[2] = p[0], p[1], p[2]
					}
					for e, ec := range r.ExtraChannels {
						if ec.Type == ExtraChannelBlack && r.ColorChannels+e < len(rPlanes) && len(rPlanes[r.ColorChannels+e]) >= nPix {
							bk := append([]float32(nil), rPlanes[r.ColorChannels+e][:nPix]...)
							for i := range nPix {
								if a := pAlpha[i]; a > 1e-6 {
									bk[i] /= a
								} else {
									bk[i] = 0
								}
							}
							cmsSrc[r.ColorChannels+e] = bk
						}
					}
				}
				cmsIn, _ := prepareCMYKPlanesForCMS(cmsSrc, r.ExtraChannels, r.ColorChannels, r.ICCProfile)
				cmsSrcNits := float32(255.0)
				cicp := parseICCCICPOnly(r.ICCProfile, r.ColorEncoding.RenderingIntent)
				if cicp != nil {
					switch cicp.TransferFunction {
					case TransferHLG:
						hlgNits := r.ToneMapping.IntensityTarget
						if hlgNits <= 0 {
							hlgNits = 1000.0
						}
						cmsSrcNits = hlgNits
					case TransferPQ:
						cmsSrcNits = 10000.0
					}
				}
				var conv [][]float32
				var cmsOK bool
				if o.CMS != nil {
					res, cerr := o.CMS.Transform(ctx, CMSTransformRequest{
						SrcColorEncoding:   r.ColorEncoding,
						SrcICC:             r.ICCProfile,
						DstColorEncoding:   linSRGB,
						Planes:             cmsIn,
						NumColor:           r.ColorChannels,
						SrcNits:            cmsSrcNits,
						DstNits:            255.0,
						OpsinInverseMatrix: defaultOpsinInverseMatrix,
					})
					if cerr != nil {
						return [3][]float32{}, cerr
					}
					if len(res) >= 3 {
						conv, cmsOK = res, true
					}
				} else {
					prof, perr := parseICCProfileWithOptions(ctx, r.ICCProfile, o.Limits, iccLoadA2B)
					if perr != nil {
						return [3][]float32{}, perr
					}
					if prof != nil {
						res, ok, cerr := (builtinCMS{limits: o.Limits}).transformWithProfilesCtx(ctx, r.ColorEncoding, prof, linSRGB, nil, cmsIn, r.ColorChannels, cmsSrcNits, 255.0, defaultOpsinInverseMatrix)
						if cerr != nil {
							return [3][]float32{}, cerr
						}
						if ok && len(res) >= 3 {
							conv, cmsOK = res, true
						}
					}
				}
				if cmsOK {
					copy(p[0], conv[0])
					copy(p[1], conv[1])
					copy(p[2], conv[2])
				} else {
					applyTransferEOTF(p[0], p[1], p[2], r.ColorEncoding, 255.0)
				}
			} else {
				applyTransferEOTF(p[0], p[1], p[2], r.ColorEncoding, 255.0)
			}
		} else {
			eotfNits := float32(255.0)
			hlgScale := float32(1.0)
			if isHDRTransfer(r.ColorEncoding) && r.ColorEncoding.TransferFunction == TransferHLG {
				it := r.ToneMapping.IntensityTarget
				if it <= 0 {
					it = 1000.0
				}
				eotfNits = it
				hlgScale = it / 255.0
			} else if !r.ColorEncoding.HaveGamma && r.ColorEncoding.TransferFunction == TransferLinear && r.ToneMapping.IntensityTarget > 255.0 {
				eotfNits = r.ToneMapping.IntensityTarget
				hlgScale = eotfNits / 255.0
			}
			applyTransferEOTF(p[0], p[1], p[2], r.ColorEncoding, eotfNits)
			if hlgScale != 1.0 {
				for c := range 3 {
					for i := range nPix {
						p[c][i] *= hlgScale
					}
				}
			}
			if m, need := linearSRGBToTargetMatrix(r.ColorEncoding); need {
				if invM, ok := mat3Inv(m); ok {
					applyMat3Planes(p[0][:nPix], p[1][:nPix], p[2][:nPix], invM)
				}
			}
		}
		return p, nil
	}
	sdrLin, err := linearize(sdr, sdrPlanes)
	if err != nil {
		return nil, err
	}
	hdrLin, err := linearize(hdr, hdrPlanes)
	if err != nil {
		return nil, err
	}
	workRaster := hdr
	if o.UseBaseColorSpace {
		workRaster = sdr
	}
	workCE := workRaster.ColorEncoding
	var workMat mat3
	needWorkMat := false
	if workRaster.ColorEncoding.WantICC && len(workRaster.ICCProfile) > 0 {
		var mtrc *iccMatrixTRC
		if parseICCCICPOnly(workRaster.ICCProfile, workRaster.ColorEncoding.RenderingIntent) == nil {
			mtrc = parseICCMatrixTRC(workRaster.ICCProfile)
		}
		var workProf *iccProfileParsed
		if mtrc == nil {
			var perr error
			workProf, perr = parseICCProfileWithOptions(ctx, workRaster.ICCProfile, o.Limits, 0)
			if perr != nil {
				return nil, perr
			}
			if workProf != nil {
				mtrc = workProf.mtrc
			}
		}
		if workProf != nil && workProf.hasCICP {
			if m, need := linearSRGBToTargetMatrix(workProf.cicpCE); need {
				workMat = m
				needWorkMat = true
			}
			workCE = workProf.cicpCE
		} else if mtrc != nil && !mtrc.isGray {
			if invM, ok := mat3Inv(mtrc.iccToSRGB); ok {
				workMat = invM
				needWorkMat = true
				workCE = linearColorEncodingFromSRGBMatrix(mtrc.iccToSRGB)
			}
		}
	} else if m, need := linearSRGBToTargetMatrix(workRaster.ColorEncoding); need {
		workMat = m
		needWorkMat = true
	}
	if needWorkMat {
		applyMat3Planes(sdrLin[0][:nPix], sdrLin[1][:nPix], sdrLin[2][:nPix], workMat)
		applyMat3Planes(hdrLin[0][:nPix], hdrLin[1][:nPix], hdrLin[2][:nPix], workMat)
	}
	hdrPeak := 1.0
	for c := range 3 {
		for i := range nPix {
			if v := float64(hdrLin[c][i]); v > hdrPeak {
				hdrPeak = v
			}
		}
	}
	gmCh := 1
	if o.MultiChannel {
		gmCh = 3
	}
	logPlanes := make([][]float64, gmCh)
	var minG, maxG [3]float64
	for c := range gmCh {
		logPlanes[c] = make([]float64, nPix)
		minG[c] = math.Inf(1)
		maxG[c] = math.Inf(-1)
	}
	wr, wg, wb := hlgLumaWeights(workCE)
	for i := range nPix {
		if gmCh == 1 {
			sy := max(0.0, wr*float64(sdrLin[0][i])+wg*float64(sdrLin[1][i])+wb*float64(sdrLin[2][i]))
			hy := max(0.0, wr*float64(hdrLin[0][i])+wg*float64(hdrLin[1][i])+wb*float64(hdrLin[2][i]))
			g := math.Log2(max(1e-9, hy+o.AltOffset) / max(1e-9, sy+o.BaseOffset))
			if o.BackwardDirection {
				g = -g
			}
			logPlanes[0][i] = g
			if g < minG[0] {
				minG[0] = g
			}
			if g > maxG[0] {
				maxG[0] = g
			}
		} else {
			for c := range 3 {
				sv := max(0.0, float64(sdrLin[c][i]))
				hv := max(0.0, float64(hdrLin[c][i]))
				g := math.Log2(max(1e-9, hv+o.AltOffset) / max(1e-9, sv+o.BaseOffset))
				if o.BackwardDirection {
					g = -g
				}
				logPlanes[c][i] = g
				if g < minG[c] {
					minG[c] = g
				}
				if g > maxG[c] {
					maxG[c] = g
				}
			}
		}
	}
	for c := range gmCh {
		if maxG[c] <= minG[c]+1e-6 {
			maxG[c] = minG[c] + 1e-3
		}
	}
	if gmCh == 1 {
		minG[1], minG[2] = minG[0], minG[0]
		maxG[1], maxG[2] = maxG[0], maxG[0]
	}
	gw := 1 + (w-1)/o.Downsample
	gh := 1 + (h-1)/o.Downsample
	gmRaster, err := NewRaster(gw, gh, gmCh, nil)
	if err != nil {
		return nil, err
	}
	gmBPS := o.BitDepth
	if gmBPS == 0 {
		gmBPS = 8
	}
	gmRaster.BitDepth = BitDepth{BitsPerSample: gmBPS}
	gmRaster.ColorEncoding = ColorEncoding{
		ColorSpace:       ColorSpaceGray,
		WhitePoint:       WhitePointD65,
		TransferFunction: TransferLinear,
		RenderingIntent:  IntentRelative,
	}
	if gmCh == 3 {
		gmRaster.ColorEncoding.ColorSpace = ColorSpaceRGB
		gmRaster.ColorEncoding.Primaries = PrimariesSRGB
	}
	for c := range gmCh {
		span := maxG[c] - minG[c]
		dst := gmRaster.Planes[c]
		for y := range gh {
			sy0 := y * o.Downsample
			sy1 := min(sy0+o.Downsample, h)
			for x := range gw {
				sx0 := x * o.Downsample
				sx1 := min(sx0+o.Downsample, w)
				var sum float64
				for sy := sy0; sy < sy1; sy++ {
					for sx := sx0; sx < sx1; sx++ {
						sum += logPlanes[c][sy*w+sx]
					}
				}
				avg := sum / float64((sy1-sy0)*(sx1-sx0))
				norm := clamp01((avg - minG[c]) / span)
				if o.Gamma != 1.0 {
					norm = math.Pow(norm, o.Gamma)
				}
				dst[y*gw+x] = float32(norm)
			}
		}
	}
	baseHeadroom := max(0.0, o.BaseHeadroom)
	altHeadroom := max(0.0, o.AltHeadroom)
	if o.AltHeadroom == 0 && !o.BackwardDirection {
		altHeadroom = max(baseHeadroom, math.Log2(max(1.0, hdrPeak)))
		if altHeadroom <= baseHeadroom {
			altHeadroom = max(baseHeadroom+1.0, max(maxG[0], max(maxG[1], maxG[2])))
		}
	}
	meta := GainMapMetadata{
		MultiChannel:      o.MultiChannel,
		UseBaseColorSpace: o.UseBaseColorSpace,
		BackwardDirection: o.BackwardDirection,
		BaseHDRHeadroom:   baseHeadroom,
		AltHDRHeadroom:    altHeadroom,
		GainMapMin:        minG,
		GainMapMax:        maxG,
		Gamma:             [3]float64{o.Gamma, o.Gamma, o.Gamma},
		BaseOffset:        [3]float64{o.BaseOffset, o.BaseOffset, o.BaseOffset},
		AltOffset:         [3]float64{o.AltOffset, o.AltOffset, o.AltOffset},
	}
	metaBytes, err := EncodeGainMapMetadata(meta)
	if err != nil {
		return nil, err
	}
	encOpts := EncodeOptions{
		Format:   FormatCodestream,
		Lossless: o.Lossless,
		Distance: o.Distance,
		Limits:   o.Limits,
	}
	if !encOpts.Lossless && encOpts.Distance <= 0 {
		encOpts.Distance = 0.5
	}
	var gmCS bytes.Buffer
	if err := EncodeRaster(ctx, &gmCS, gmRaster, &encOpts); err != nil {
		return nil, err
	}
	res := &GainMap{
		Version:    0,
		Metadata:   metaBytes,
		Codestream: gmCS.Bytes(),
	}
	if !o.UseBaseColorSpace {
		if hdr.ColorEncoding.WantICC && len(hdr.ICCProfile) == 0 {
			return nil, formatErr("gainmap", "alternate HDR raster has WantICC without ICCProfile")
		}
		res.HasAltColor = true
		res.AltColorEncoding = hdr.ColorEncoding
		res.AltICC = append([]byte(nil), hdr.ICCProfile...)
	}
	return res, nil
}

// CreateICCProfile 根据枚举色彩编码合成合规的ICC v4配置文件字节（支持RGB、灰度与XYB，自动附带ICC.1:2022 cicp标签）
// 入参: ce 待合成的枚举色彩编码配置（须为RGB、灰度或XYB且非WantICC）
// 返回: []byte 合成的ICC v4配置文件字节, error 色彩编码不支持或原色奇异时返回错误
func CreateICCProfile(ce ColorEncoding) ([]byte, error) {
	if ce.WantICC || (ce.ColorSpace != ColorSpaceRGB && ce.ColorSpace != ColorSpaceGray && ce.ColorSpace != ColorSpaceXYB) {
		return nil, formatErr("color", "CreateICCProfile requires enumerated RGB, Gray or XYB ColorEncoding")
	}
	if ce.ColorSpace == ColorSpaceXYB {
		return createXYBICCProfile(ce.RenderingIntent), nil
	}
	if ce.WhitePoint == 0 {
		ce.WhitePoint = WhitePointD65
	}
	if ce.ColorSpace == ColorSpaceRGB && ce.Primaries == 0 {
		ce.Primaries = PrimariesSRGB
	}
	if !ce.HaveGamma && ce.TransferFunction == 0 {
		ce.TransferFunction = TransferSRGB
	}
	if !ce.HaveGamma && ce.TransferFunction == TransferUnknown {
		return nil, formatErr("color", "CreateICCProfile forbids unknown transfer function")
	}
	wpXY := whitePointXY(ce)
	if math.IsNaN(wpXY.X) || math.IsInf(wpXY.X, 0) || math.IsNaN(wpXY.Y) || math.IsInf(wpXY.Y, 0) || wpXY.Y <= 1e-6 || wpXY.X < 0 || wpXY.X+wpXY.Y > 1.0 {
		return nil, formatErr("color", "invalid white point in ColorEncoding")
	}
	if ce.ColorSpace == ColorSpaceRGB && ce.Primaries == PrimariesCustom {
		for _, pt := range [3]XYChromaticity{ce.CustomRed, ce.CustomGreen, ce.CustomBlue} {
			if math.IsNaN(pt.X) || math.IsInf(pt.X, 0) || math.IsNaN(pt.Y) || math.IsInf(pt.Y, 0) || pt.Y <= 1e-6 {
				return nil, formatErr("color", "invalid custom primaries in ColorEncoding")
			}
		}
	}
	wx, wy, wz := xyToXYZ(wpXY)
	adapt := bradfordAdaptXYZ(wx, wy, wz, iccD50WhiteXYZ[0], iccD50WhiteXYZ[1], iccD50WhiteXYZ[2])
	for _, v := range adapt {
		if math.IsNaN(v) || math.IsInf(v, 0) || math.Abs(v) > 32767.0 {
			return nil, formatErr("color", "chromatic adaptation matrix out of ICC range")
		}
	}
	putS15F16 := func(buf []byte, v float64) {
		binary.BigEndian.PutUint32(buf, uint32(int32(math.Round(v*65536.0))))
	}
	makeXYZTag := func(x, y, z float64) []byte {
		b := make([]byte, 20)
		copy(b[0:4], "XYZ ")
		putS15F16(b[8:12], x)
		putS15F16(b[12:16], y)
		putS15F16(b[16:20], z)
		return b
	}
	makeSF32Tag := func(m mat3) []byte {
		b := make([]byte, 44)
		copy(b[0:4], "sf32")
		for i := range 9 {
			putS15F16(b[8+i*4:12+i*4], m[i])
		}
		return b
	}
	makeMLUCTag := func(text string) []byte {
		b := make([]byte, 28+len(text)*2)
		copy(b[0:4], "mluc")
		binary.BigEndian.PutUint32(b[8:12], 1)
		binary.BigEndian.PutUint32(b[12:16], 12)
		copy(b[16:20], "enUS")
		binary.BigEndian.PutUint32(b[20:24], uint32(len(text)*2))
		binary.BigEndian.PutUint32(b[24:28], 28)
		for i := range len(text) {
			b[28+i*2+1] = text[i]
		}
		return b
	}
	makeParaTag := func(ft uint16, ps ...float64) []byte {
		b := make([]byte, 12+len(ps)*4)
		copy(b[0:4], "para")
		binary.BigEndian.PutUint16(b[8:10], ft)
		for i, v := range ps {
			putS15F16(b[12+i*4:16+i*4], v)
		}
		return b
	}
	makeCurvLUT := func(fn func(float64) float64) []byte {
		const n = 4096
		b := make([]byte, 12+n*2)
		copy(b[0:4], "curv")
		binary.BigEndian.PutUint32(b[8:12], n)
		for i := range n {
			x := float64(i) / float64(n-1)
			y := clamp01(fn(x))
			binary.BigEndian.PutUint16(b[12+i*2:14+i*2], uint16(math.Round(y*65535.0)))
		}
		return b
	}
	var trcTag []byte
	if ce.HaveGamma {
		if math.IsNaN(ce.Gamma) || math.IsInf(ce.Gamma, 0) || ce.Gamma <= 0 {
			return nil, formatErr("color", "invalid gamma in ColorEncoding")
		}
		invG := 1.0 / ce.Gamma
		if invG < 1.0/32767.0 || invG > 32767.0 {
			return nil, formatErr("color", "gamma out of ICC s15Fixed16 range")
		}
		trcTag = makeParaTag(0, invG)
	} else {
		switch ce.TransferFunction {
		case TransferLinear:
			trcTag = makeParaTag(0, 1.0)
		case TransferSRGB:
			trcTag = makeParaTag(3, 2.4, 1.0/1.055, 0.055/1.055, 1.0/12.92, 0.04045)
		case Transfer709:
			trcTag = makeParaTag(3, 1.0/0.45, 1.0/1.099, 0.099/1.099, 1.0/4.5, 0.081)
		case TransferDCI:
			trcTag = makeParaTag(0, 2.6)
		case TransferPQ:
			trcTag = makeCurvLUT(func(x float64) float64 {
				return pqToLinear(x, 10000.0)
			})
		case TransferHLG:
			trcTag = makeCurvLUT(hlgChannelToScene)
		default:
			return nil, formatErr("color", "unsupported transfer function for CreateICCProfile")
		}
	}
	type iccTagEntry struct {
		sig  string
		data []byte
	}
	entries := []iccTagEntry{
		{"desc", makeMLUCTag("jxlgo")},
		{"cprt", makeMLUCTag("jxlgo")},
		{"wtpt", makeXYZTag(iccD50WhiteXYZ[0], iccD50WhiteXYZ[1], iccD50WhiteXYZ[2])},
		{"chad", makeSF32Tag(adapt)},
	}
	if ce.ColorSpace == ColorSpaceGray {
		entries = append(entries, iccTagEntry{"kTRC", trcTag})
	} else {
		rgbXYZ, ok := rgbToXYZMatrix(ce)
		if !ok {
			return nil, formatErr("color", "singular primaries in ColorEncoding")
		}
		d50Mat := mat3Mul(adapt, rgbXYZ)
		for _, v := range d50Mat {
			if math.IsNaN(v) || math.IsInf(v, 0) || math.Abs(v) > 32767.0 {
				return nil, formatErr("color", "primaries matrix out of ICC s15Fixed16 range")
			}
		}
		entries = append(entries,
			iccTagEntry{"rXYZ", makeXYZTag(d50Mat[0], d50Mat[3], d50Mat[6])},
			iccTagEntry{"gXYZ", makeXYZTag(d50Mat[1], d50Mat[4], d50Mat[7])},
			iccTagEntry{"bXYZ", makeXYZTag(d50Mat[2], d50Mat[5], d50Mat[8])},
			iccTagEntry{"rTRC", trcTag},
			iccTagEntry{"gTRC", trcTag},
			iccTagEntry{"bTRC", trcTag},
		)
		if cicp, ok := cicpTagFromColorEncoding(ce); ok {
			entries = append(entries, iccTagEntry{"cicp", cicp})
		}
	}
	off := 132 + len(entries)*12
	offsets := make([]int, len(entries))
	trcOff := -1
	for i, e := range entries {
		if (e.sig == "gTRC" || e.sig == "bTRC") && trcOff >= 0 {
			offsets[i] = trcOff
			continue
		}
		offsets[i] = off
		if e.sig == "rTRC" {
			trcOff = off
		}
		off += (len(e.data) + 3) &^ 3
	}
	out := make([]byte, off)
	binary.BigEndian.PutUint32(out[0:4], uint32(off))
	out[8] = 4
	out[9] = 0x40
	copy(out[12:16], "mntr")
	if ce.ColorSpace == ColorSpaceGray {
		copy(out[16:20], "GRAY")
	} else {
		copy(out[16:20], "RGB ")
	}
	copy(out[20:24], "XYZ ")
	copy(out[36:40], "acsp")
	binary.BigEndian.PutUint32(out[64:68], uint32(ce.RenderingIntent)&3)
	putS15F16(out[68:72], iccD50WhiteXYZ[0])
	putS15F16(out[72:76], iccD50WhiteXYZ[1])
	putS15F16(out[76:80], iccD50WhiteXYZ[2])
	binary.BigEndian.PutUint32(out[128:132], uint32(len(entries)))
	for i, e := range entries {
		base := 132 + i*12
		copy(out[base:base+4], e.sig)
		binary.BigEndian.PutUint32(out[base+4:base+8], uint32(offsets[i]))
		binary.BigEndian.PutUint32(out[base+8:base+12], uint32(len(e.data)))
		if (e.sig == "gTRC" || e.sig == "bTRC") && trcOff >= 0 {
			continue
		}
		copy(out[offsets[i]:], e.data)
	}
	finalizeICCHeader(out)
	return out, nil
}

// scaleXYBPlanes 使用SIMD与多核分片将内部原始XYB平面就地缩放为符合libjxl与XYB ICC约定的Scaled XYB范围
// 入参: x X通道平面, y Y通道平面, b B通道平面
func scaleXYBPlanes(x, y, b []float32) {
	n := len(x)
	if n == 0 || len(y) < n || len(b) < n {
		return
	}
	nw := runtime.GOMAXPROCS(0)
	if nw <= 1 || n < 65536 {
		args := scaleXYBArgs{x: &x[0], y: &y[0], b: &b[0], n: int64(n)}
		scaleXYBPlanesSIMD(&args)
		return
	}
	if maxW := n / 32768; nw > maxW {
		nw = maxW
	}
	runWorkerSlots(nw, func(w int) {
		s := (w * n / nw) &^ 7
		e := ((w + 1) * n / nw) &^ 7
		if w == nw-1 {
			e = n
		}
		args := scaleXYBArgs{x: &x[s], y: &y[s], b: &b[s], n: int64(e - s)}
		scaleXYBPlanesSIMD(&args)
	})
}

// unscaleXYBPlanes 使用SIMD与多核分片将外部Scaled XYB平面就地还原为内部原始XYB数值
// 入参: x Scaled X通道平面, y Scaled Y通道平面, b Scaled B通道平面
func unscaleXYBPlanes(x, y, b []float32) {
	n := len(x)
	if n == 0 || len(y) < n || len(b) < n {
		return
	}
	nw := runtime.GOMAXPROCS(0)
	if nw <= 1 || n < 65536 {
		args := scaleXYBArgs{x: &x[0], y: &y[0], b: &b[0], n: int64(n)}
		unscaleXYBPlanesSIMD(&args)
		return
	}
	if maxW := n / 32768; nw > maxW {
		nw = maxW
	}
	runWorkerSlots(nw, func(w int) {
		s := (w * n / nw) &^ 7
		e := ((w + 1) * n / nw) &^ 7
		if w == nw-1 {
			e = n
		}
		args := scaleXYBArgs{x: &x[s], y: &y[s], b: &b[s], n: int64(e - s)}
		unscaleXYBPlanesSIMD(&args)
	})
}

// finalizeICCHeader 填充符合ICC.1:2022规范的创建日期并按标准计算写入Profile ID MD5校验值
// 入参: out 待完善头部的ICC配置字节切片（长度至少128字节）
func finalizeICCHeader(out []byte) {
	if len(out) < 128 {
		return
	}
	binary.BigEndian.PutUint16(out[24:26], 2026)
	binary.BigEndian.PutUint16(out[26:28], 1)
	binary.BigEndian.PutUint16(out[28:30], 1)
	var savedFlags [4]byte
	var savedIntent [4]byte
	copy(savedFlags[:], out[44:48])
	copy(savedIntent[:], out[64:68])
	clear(out[44:48])
	clear(out[64:68])
	clear(out[84:100])
	sum := md5.Sum(out)
	copy(out[44:48], savedFlags[:])
	copy(out[64:68], savedIntent[:])
	copy(out[84:100], sum[:])
}

// createXYBICCProfile 构造符合ICC.1:2022 spac规范的libjxl Scaled XYB色彩空间配置文件（含解析A2B0、B2A0与D65至D50色度适配chad标签）
// 入参: intent 渲染意图
// 返回: []byte 合成的XYB ICC配置文件字节
func createXYBICCProfile(intent RenderingIntent) []byte {
	putS15F16 := func(buf []byte, v float64) {
		binary.BigEndian.PutUint32(buf, uint32(int32(math.Round(v*65536.0))))
	}
	makeXYZTag := func(x, y, z float64) []byte {
		b := make([]byte, 20)
		copy(b[0:4], "XYZ ")
		putS15F16(b[8:12], x)
		putS15F16(b[12:16], y)
		putS15F16(b[16:20], z)
		return b
	}
	makeMLUCTag := func(text string) []byte {
		b := make([]byte, 28+len(text)*2)
		copy(b[0:4], "mluc")
		binary.BigEndian.PutUint32(b[8:12], 1)
		binary.BigEndian.PutUint32(b[12:16], 12)
		copy(b[16:20], "enUS")
		binary.BigEndian.PutUint32(b[20:24], uint32(len(text)*2))
		binary.BigEndian.PutUint32(b[24:28], 28)
		for i := range len(text) {
			b[28+i*2+1] = text[i]
		}
		return b
	}
	makeParaGamma := func(gamma float64) []byte {
		b := make([]byte, 16)
		copy(b[0:4], "para")
		putS15F16(b[12:16], gamma)
		return b
	}
	makeParaType1 := func(gamma, a, bVal float64) []byte {
		b := make([]byte, 24)
		copy(b[0:4], "para")
		binary.BigEndian.PutUint16(b[8:10], 1)
		putS15F16(b[12:16], gamma)
		putS15F16(b[16:20], a)
		putS15F16(b[20:24], bVal)
		return b
	}
	srgbToXYZD65, _ := rgbToXYZMatrix(defaultColorEncoding(false))
	wx, wy, wz := xyToXYZ(whitePointXY(defaultColorEncoding(false)))
	adapt := bradfordAdaptXYZ(wx, wy, wz, iccD50WhiteXYZ[0], iccD50WhiteXYZ[1], iccD50WhiteXYZ[2])
	d50Mat := mat3Mul(adapt, srgbToXYZD65)
	d50InvMat, _ := mat3Inv(d50Mat)
	chad := make([]byte, 44)
	copy(chad[0:4], "sf32")
	for i := range 9 {
		putS15F16(chad[8+i*4:12+i*4], adapt[i])
	}
	const (
		pcsMax   = 1.0 + 32767.0/32768.0
		uMin     = -0.15
		uMax     = 1.45
		uSpan    = uMax - uMin
		b2aGrid  = 17
		b2aGridN = b2aGrid * b2aGrid * b2aGrid
		b2aGamma = 2.2
	)
	oim := defaultOpsinInverseMatrix
	var invOpsin mat3
	for i := range 9 {
		invOpsin[i] = float64(oim.Matrix[i])
	}
	b0, b1, b2 := float64(oim.OpsinBias[0]), float64(oim.OpsinBias[1]), float64(oim.OpsinBias[2])
	cb0, cb1, cb2 := math.Cbrt(b0), math.Cbrt(b1), math.Cbrt(b2)
	idCurve := make([]byte, 12)
	copy(idCurve[0:4], "curv")
	idCurveBlock := make([]byte, 36)
	copy(idCurveBlock[0:12], idCurve)
	copy(idCurveBlock[12:24], idCurve)
	copy(idCurveBlock[24:36], idCurve)
	a2bMCurve := makeParaType1(3.0, uSpan/uMax, uMin/uMax)
	a2bMBlock := make([]byte, 72)
	copy(a2bMBlock[0:24], a2bMCurve)
	copy(a2bMBlock[24:48], a2bMCurve)
	copy(a2bMBlock[48:72], a2bMCurve)
	a2bMat := mat3Mul(d50Mat, invOpsin)
	uCubeOverPCS := (uMax * uMax * uMax) / pcsMax
	a2bMatBuf := make([]byte, 48)
	for i := range 9 {
		putS15F16(a2bMatBuf[i*4:i*4+4], a2bMat[i]*uCubeOverPCS)
	}
	ox, oy, oz := mat3Vec(a2bMat, b0/pcsMax, b1/pcsMax, b2/pcsMax)
	putS15F16(a2bMatBuf[36:40], ox)
	putS15F16(a2bMatBuf[40:44], oy)
	putS15F16(a2bMatBuf[44:48], oz)
	const (
		a2bBOff    = 32
		a2bMatOff  = a2bBOff + 36
		a2bMOff    = a2bMatOff + 48
		a2bCLUTOff = a2bMOff + 72
		a2bCLUTLen = 20 + 8*6
	)
	a2b := make([]byte, a2bCLUTOff+a2bCLUTLen)
	copy(a2b[0:4], "mAB ")
	a2b[8] = 3
	a2b[9] = 3
	binary.BigEndian.PutUint32(a2b[12:16], a2bBOff)
	binary.BigEndian.PutUint32(a2b[16:20], a2bMatOff)
	binary.BigEndian.PutUint32(a2b[20:24], a2bMOff)
	binary.BigEndian.PutUint32(a2b[24:28], a2bCLUTOff)
	binary.BigEndian.PutUint32(a2b[28:32], a2bBOff)
	copy(a2b[a2bBOff:], idCurveBlock)
	copy(a2b[a2bMatOff:], a2bMatBuf)
	copy(a2b[a2bMOff:], a2bMBlock)
	a2b[a2bCLUTOff] = 2
	a2b[a2bCLUTOff+1] = 2
	a2b[a2bCLUTOff+2] = 2
	a2b[a2bCLUTOff+16] = 2
	off := a2bCLUTOff + 20
	for ix := range 2 {
		xv := float64(ix)/scaledXYBMulX - scaledXYBOffX
		for iy := range 2 {
			yv := float64(iy)/scaledXYBMulY - scaledXYBOffY
			for ib := range 2 {
				byv := float64(ib)/scaledXYBMulB - scaledXYBOffB
				uL := clamp01((((yv + xv) - cb0) - uMin) / uSpan)
				uM := clamp01((((yv - xv) - cb1) - uMin) / uSpan)
				uS := clamp01((((byv + yv) - cb2) - uMin) / uSpan)
				binary.BigEndian.PutUint16(a2b[off:off+2], uint16(math.Round(uL*65535.0)))
				binary.BigEndian.PutUint16(a2b[off+2:off+4], uint16(math.Round(uM*65535.0)))
				binary.BigEndian.PutUint16(a2b[off+4:off+6], uint16(math.Round(uS*65535.0)))
				off += 6
			}
		}
	}
	b2aMCurve := makeParaGamma(1.0 / b2aGamma)
	b2aMBlock := make([]byte, 48)
	copy(b2aMBlock[0:16], b2aMCurve)
	copy(b2aMBlock[16:32], b2aMCurve)
	copy(b2aMBlock[32:48], b2aMCurve)
	b2aMatBuf := make([]byte, 48)
	for i := range 9 {
		putS15F16(b2aMatBuf[i*4:i*4+4], d50InvMat[i]*pcsMax)
	}
	const (
		b2aBOff    = 32
		b2aMatOff  = b2aBOff + 36
		b2aMOff    = b2aMatOff + 48
		b2aCLUTOff = b2aMOff + 48
		b2aCLUTLen = 20 + b2aGridN*6
	)
	b2a := make([]byte, b2aCLUTOff+b2aCLUTLen)
	copy(b2a[0:4], "mBA ")
	b2a[8] = 3
	b2a[9] = 3
	binary.BigEndian.PutUint32(b2a[12:16], b2aBOff)
	binary.BigEndian.PutUint32(b2a[16:20], b2aMatOff)
	binary.BigEndian.PutUint32(b2a[20:24], b2aMOff)
	binary.BigEndian.PutUint32(b2a[24:28], b2aCLUTOff)
	binary.BigEndian.PutUint32(b2a[28:32], b2aBOff)
	copy(b2a[b2aBOff:], idCurveBlock)
	copy(b2a[b2aMatOff:], b2aMatBuf)
	copy(b2a[b2aMOff:], b2aMBlock)
	b2a[b2aCLUTOff] = b2aGrid
	b2a[b2aCLUTOff+1] = b2aGrid
	b2a[b2aCLUTOff+2] = b2aGrid
	b2a[b2aCLUTOff+16] = 2
	lr := make([]float32, b2aGridN)
	lg := make([]float32, b2aGridN)
	lb := make([]float32, b2aGridN)
	idx := 0
	for ir := range b2aGrid {
		rv := float32(math.Pow(float64(ir)/float64(b2aGrid-1), b2aGamma))
		for ig := range b2aGrid {
			gv := float32(math.Pow(float64(ig)/float64(b2aGrid-1), b2aGamma))
			for ib := range b2aGrid {
				bv := float32(math.Pow(float64(ib)/float64(b2aGrid-1), b2aGamma))
				lr[idx], lg[idx], lb[idx] = rv, gv, bv
				idx++
			}
		}
	}
	rx, ry, rb := linearSRGBToXYB(lr, lg, lb, oim, 255.0)
	off = b2aCLUTOff + 20
	for i := range b2aGridN {
		sx := clamp01((float64(rx[i]) + scaledXYBOffX) * scaledXYBMulX)
		sy := clamp01((float64(ry[i]) + scaledXYBOffY) * scaledXYBMulY)
		sb := clamp01((float64(rb[i]-ry[i]) + scaledXYBOffB) * scaledXYBMulB)
		binary.BigEndian.PutUint16(b2a[off:off+2], uint16(math.Round(sx*65535.0)))
		binary.BigEndian.PutUint16(b2a[off+2:off+4], uint16(math.Round(sy*65535.0)))
		binary.BigEndian.PutUint16(b2a[off+4:off+6], uint16(math.Round(sb*65535.0)))
		off += 6
	}
	type iccTagEntry struct {
		sig  string
		data []byte
	}
	entries := []iccTagEntry{
		{"desc", makeMLUCTag("jxlgo XYB")},
		{"cprt", makeMLUCTag("jxlgo")},
		{"wtpt", makeXYZTag(iccD50WhiteXYZ[0], iccD50WhiteXYZ[1], iccD50WhiteXYZ[2])},
		{"chad", chad},
		{"A2B0", a2b},
		{"B2A0", b2a},
	}
	cur := 132 + len(entries)*12
	offsets := make([]int, len(entries))
	for i, e := range entries {
		offsets[i] = cur
		cur += (len(e.data) + 3) &^ 3
	}
	out := make([]byte, cur)
	binary.BigEndian.PutUint32(out[0:4], uint32(cur))
	out[8] = 4
	out[9] = 0x40
	copy(out[12:16], "spac")
	copy(out[16:20], "RGB ")
	copy(out[20:24], "XYZ ")
	copy(out[36:40], "acsp")
	binary.BigEndian.PutUint32(out[64:68], uint32(intent)&3)
	putS15F16(out[68:72], iccD50WhiteXYZ[0])
	putS15F16(out[72:76], iccD50WhiteXYZ[1])
	putS15F16(out[76:80], iccD50WhiteXYZ[2])
	binary.BigEndian.PutUint32(out[128:132], uint32(len(entries)))
	for i, e := range entries {
		base := 132 + i*12
		copy(out[base:base+4], e.sig)
		binary.BigEndian.PutUint32(out[base+4:base+8], uint32(offsets[i]))
		binary.BigEndian.PutUint32(out[base+8:base+12], uint32(len(e.data)))
		copy(out[offsets[i]:], e.data)
	}
	finalizeICCHeader(out)
	return out
}

// cicpTagFromColorEncoding 将匹配ITU-T H.273标准的RGB色彩编码转换为12字节ICC.1:2022 cicp标签载荷
// 入参: ce 待转换的RGB色彩编码配置
// 返回: []byte 12字节cicp标签数据, bool 是否存在对应的标准H.273编码
func cicpTagFromColorEncoding(ce ColorEncoding) ([]byte, bool) {
	if ce.ColorSpace != ColorSpaceRGB || ce.HaveGamma || ce.WantICC {
		return nil, false
	}
	var prim byte
	switch {
	case ce.Primaries == PrimariesSRGB && ce.WhitePoint == WhitePointD65:
		prim = 1
	case ce.Primaries == PrimariesBT2100 && ce.WhitePoint == WhitePointD65:
		prim = 9
	case ce.Primaries == PrimariesP3 && ce.WhitePoint == WhitePointDCI:
		prim = 11
	case ce.Primaries == PrimariesP3 && ce.WhitePoint == WhitePointD65:
		prim = 12
	default:
		return nil, false
	}
	var tf byte
	switch ce.TransferFunction {
	case Transfer709:
		tf = 1
	case TransferLinear:
		tf = 8
	case TransferSRGB:
		tf = 13
	case TransferPQ:
		tf = 16
	case TransferDCI:
		tf = 17
	case TransferHLG:
		tf = 18
	default:
		return nil, false
	}
	return []byte{'c', 'i', 'c', 'p', 0, 0, 0, 0, prim, tf, 0, 1}, true
}

// mat3Mul 计算两个3x3矩阵的乘积
// 入参: a 左操作数矩阵, b 右操作数矩阵
// 返回: mat3 矩阵乘积结果
func mat3Mul(a, b mat3) mat3 {
	var c mat3
	for r := range 3 {
		for col := range 3 {
			c[r*3+col] = a[r*3]*b[col] + a[r*3+1]*b[3+col] + a[r*3+2]*b[6+col]
		}
	}
	return c
}

// mat3Vec 计算3x3矩阵与三维列向量的乘积
// 入参: m 3x3变换矩阵, x 向量第一分量, y 向量第二分量, z 向量第三分量
// 返回: float64 变换后第一分量, float64 变换后第二分量, float64 变换后第三分量
func mat3Vec(m mat3, x, y, z float64) (float64, float64, float64) {
	return m[0]*x + m[1]*y + m[2]*z,
		m[3]*x + m[4]*y + m[5]*z,
		m[6]*x + m[7]*y + m[8]*z
}

// mat3Inv 计算3x3矩阵的逆矩阵，奇异矩阵返回false
// 入参: m 待求逆的3x3矩阵
// 返回: mat3 逆矩阵, bool 矩阵是否可逆
func mat3Inv(m mat3) (mat3, bool) {
	c00 := m[4]*m[8] - m[5]*m[7]
	c01 := -(m[3]*m[8] - m[5]*m[6])
	c02 := m[3]*m[7] - m[4]*m[6]
	c10 := -(m[1]*m[8] - m[2]*m[7])
	c11 := m[0]*m[8] - m[2]*m[6]
	c12 := -(m[0]*m[7] - m[1]*m[6])
	c20 := m[1]*m[5] - m[2]*m[4]
	c21 := -(m[0]*m[5] - m[2]*m[3])
	c22 := m[0]*m[4] - m[1]*m[3]
	det := m[0]*c00 + m[1]*c01 + m[2]*c02
	if math.Abs(det) < 1e-18 {
		return mat3{}, false
	}
	invDet := 1.0 / det
	return mat3{
		c00 * invDet, c10 * invDet, c20 * invDet,
		c01 * invDet, c11 * invDet, c21 * invDet,
		c02 * invDet, c12 * invDet, c22 * invDet,
	}, true
}

// whitePointXY 根据色彩编码配置返回对应的CIE xy白点色度坐标
// 入参: ce 色彩编码配置
// 返回: XYChromaticity 白点色度坐标
func whitePointXY(ce ColorEncoding) XYChromaticity {
	switch ce.WhitePoint {
	case WhitePointD65:
		return XYChromaticity{X: 0.3127, Y: 0.3290}
	case WhitePointE:
		return XYChromaticity{X: 1.0 / 3.0, Y: 1.0 / 3.0}
	case WhitePointDCI:
		return XYChromaticity{X: 0.314, Y: 0.351}
	case WhitePointCustom:
		return ce.CustomWhite
	default:
		return XYChromaticity{X: 0.3127, Y: 0.3290}
	}
}

// primariesXY 根据色彩编码配置返回红绿蓝三原色的CIE xy色度坐标
// 入参: ce 色彩编码配置
// 返回: XYChromaticity 红色原色坐标, XYChromaticity 绿色原色坐标, XYChromaticity 蓝色原色坐标
func primariesXY(ce ColorEncoding) (r, g, b XYChromaticity) {
	switch ce.Primaries {
	case PrimariesBT2100:
		return XYChromaticity{0.708, 0.292}, XYChromaticity{0.170, 0.797}, XYChromaticity{0.131, 0.046}
	case PrimariesP3:
		return XYChromaticity{0.680, 0.320}, XYChromaticity{0.265, 0.690}, XYChromaticity{0.150, 0.060}
	case PrimariesCustom:
		return ce.CustomRed, ce.CustomGreen, ce.CustomBlue
	default:
		return XYChromaticity{0.639998686, 0.330010138}, XYChromaticity{0.300003784, 0.600003357}, XYChromaticity{0.150002046, 0.059997204}
	}
}

// xyToXYZ 将归一化亮度Y=1的CIE xy色度坐标转换为CIE XYZ三刺激值
// 入参: p CIE xy色度坐标
// 返回: float64 X分量, float64 Y分量, float64 Z分量
func xyToXYZ(p XYChromaticity) (float64, float64, float64) {
	if math.Abs(p.Y) < 1e-12 {
		return 0, 1, 0
	}
	return p.X / p.Y, 1.0, (1.0 - p.X - p.Y) / p.Y
}

// rgbToXYZMatrix 根据三原色与白点构建从线性RGB到CIE XYZ的3x3转换矩阵
// 入参: ce 色彩编码配置
// 返回: mat3 RGB到XYZ转换矩阵, bool 矩阵是否成功构建
func rgbToXYZMatrix(ce ColorEncoding) (mat3, bool) {
	r, g, b := primariesXY(ce)
	w := whitePointXY(ce)
	rx, ry, rz := xyToXYZ(r)
	gx, gy, gz := xyToXYZ(g)
	bx, by, bz := xyToXYZ(b)
	wx, wy, wz := xyToXYZ(w)
	prim := mat3{
		rx, gx, bx,
		ry, gy, by,
		rz, gz, bz,
	}
	invPrim, ok := mat3Inv(prim)
	if !ok {
		return mat3{}, false
	}
	sr, sg, sb := mat3Vec(invPrim, wx, wy, wz)
	return mat3{
		sr * rx, sg * gx, sb * bx,
		sr * ry, sg * gy, sb * by,
		sr * rz, sg * gz, sb * bz,
	}, true
}

// bradfordAdaptXYZ 根据源与目标CIE XYZ白点计算Bradford色度适应3x3矩阵
// 入参: sx 源白点X, sy 源白点Y, sz 源白点Z, dx 目标白点X, dy 目标白点Y, dz 目标白点Z
// 返回: mat3 Bradford色度适应矩阵
func bradfordAdaptXYZ(sx, sy, sz, dx, dy, dz float64) mat3 {
	if math.Abs(sx-dx) < 1e-7 && math.Abs(sy-dy) < 1e-7 && math.Abs(sz-dz) < 1e-7 {
		return mat3{1, 0, 0, 0, 1, 0, 0, 0, 1}
	}
	sl, sm, ss := mat3Vec(bradfordMat, sx, sy, sz)
	if math.Abs(sl) < 1e-12 || math.Abs(sm) < 1e-12 || math.Abs(ss) < 1e-12 {
		return mat3{1, 0, 0, 0, 1, 0, 0, 0, 1}
	}
	dl, dm, ds := mat3Vec(bradfordMat, dx, dy, dz)
	scale := mat3{
		dl / sl, 0, 0,
		0, dm / sm, 0,
		0, 0, ds / ss,
	}
	return mat3Mul(invBradfordMat, mat3Mul(scale, bradfordMat))
}

// bradfordAdaptMatrix 计算从源白点到目标白点的Bradford色度适应3x3矩阵
// 入参: srcW 源白点色度坐标, dstW 目标白点色度坐标
// 返回: mat3 Bradford色度适应矩阵
func bradfordAdaptMatrix(srcW, dstW XYChromaticity) mat3 {
	if math.Abs(srcW.X-dstW.X) < 1e-7 && math.Abs(srcW.Y-dstW.Y) < 1e-7 {
		return mat3{1, 0, 0, 0, 1, 0, 0, 0, 1}
	}
	sx, sy, sz := xyToXYZ(srcW)
	dx, dy, dz := xyToXYZ(dstW)
	return bradfordAdaptXYZ(sx, sy, sz, dx, dy, dz)
}

// s15Fixed16 将大端4字节ICC s15Fixed16Number定点数转换为双精度浮点数
// 入参: b 至少4字节的大端定点数切片
// 返回: float64 对应的双精度浮点值
func s15Fixed16(b []byte) float64 {
	return float64(int32(binary.BigEndian.Uint32(b[:4]))) / 65536.0
}

// parseICCCurveTag 解析ICC中的curv或para色调响应曲线标签载荷
// 入参: tagData 标签原始字节切片
// 返回: iccCurve 解析后的曲线结构, bool 标签是否合法可解析
func parseICCCurveTag(tagData []byte) (iccCurve, bool) {
	if len(tagData) < 12 {
		return iccCurve{}, false
	}
	sig := string(tagData[:4])
	switch sig {
	case "curv":
		count := binary.BigEndian.Uint32(tagData[8:12])
		if count == 0 {
			return iccCurve{kind: 0}, true
		}
		if count == 1 {
			if len(tagData) < 14 {
				return iccCurve{}, false
			}
			g := float64(binary.BigEndian.Uint16(tagData[12:14])) / 256.0
			if g <= 0 {
				return iccCurve{}, false
			}
			return iccCurve{kind: 1, gamma: g}, true
		}
		if uint64(count) > 65536 || uint64(len(tagData)-12) < uint64(count)*2 {
			return iccCurve{}, false
		}
		lut := make([]float64, count)
		for i := range count {
			lut[i] = float64(binary.BigEndian.Uint16(tagData[12+i*2:14+i*2])) / 65535.0
		}
		return iccCurve{kind: 2, lut: lut}, true
	case "para":
		ft := binary.BigEndian.Uint16(tagData[8:10])
		var need int
		switch ft {
		case 0:
			need = 1
		case 1:
			need = 3
		case 2:
			need = 4
		case 3:
			need = 5
		case 4:
			need = 7
		default:
			return iccCurve{}, false
		}
		if len(tagData) < 12+need*4 {
			return iccCurve{}, false
		}
		c := iccCurve{kind: 3, funcType: ft}
		for i := range need {
			c.params[i] = s15Fixed16(tagData[12+i*4:])
		}
		if c.params[0] <= 0 {
			return iccCurve{}, false
		}
		if (ft == 1 || ft == 2) && c.params[1] == 0 {
			return iccCurve{}, false
		}
		return c, true
	default:
		return iccCurve{}, false
	}
}

// parseICCMatrixTRC 解析ICC配置文件中的Matrix-TRC色彩变换参数，非Matrix-TRC配置返回nil
// 入参: profile 原始ICC配置文件字节
// 返回: *iccMatrixTRC 解析得到的Matrix-TRC参数指针（不支持或无效时返回nil）
func parseICCMatrixTRC(profile []byte) *iccMatrixTRC {
	if len(profile) < 132 || string(profile[36:40]) != "acsp" {
		return nil
	}
	cs := string(profile[16:20])
	pcs := string(profile[20:24])
	if cs == "GRAY" {
		if pcs != "XYZ " && pcs != "Lab " {
			return nil
		}
	} else if cs != "RGB " || pcs != "XYZ " {
		return nil
	}
	tagCount := binary.BigEndian.Uint32(profile[128:132])
	if uint64(tagCount) > 4096 || 132+uint64(tagCount)*12 > uint64(len(profile)) {
		return nil
	}
	getTag := func(sig string) []byte {
		for i := range tagCount {
			off := 132 + int(i)*12
			if string(profile[off:off+4]) == sig {
				tOff := uint64(binary.BigEndian.Uint32(profile[off+4 : off+8]))
				tSz := uint64(binary.BigEndian.Uint32(profile[off+8 : off+12]))
				if tOff <= uint64(len(profile)) && tSz <= uint64(len(profile))-tOff {
					return profile[tOff : tOff+tSz]
				}
				return nil
			}
		}
		return nil
	}
	if getTag("A2B0") != nil || getTag("A2B1") != nil || getTag("A2B2") != nil ||
		getTag("B2A0") != nil || getTag("B2A1") != nil || getTag("B2A2") != nil {
		return nil
	}
	if cs == "RGB " {
		if cicp := getTag("cicp"); len(cicp) >= 12 && string(cicp[:4]) == "cicp" && cicp[10] == 0 && cicp[11] == 1 && (cicp[9] == 16 || cicp[9] == 18) {
			return nil
		}
	}
	if cs == "GRAY" {
		kData := getTag("kTRC")
		kCurve, ok := parseICCCurveTag(kData)
		if !ok {
			return nil
		}
		return &iccMatrixTRC{
			isGray: true,
			trc:    [3]iccCurve{kCurve, kCurve, kCurve},
		}
	}
	parseXYZ := func(sig string) ([3]float64, bool) {
		td := getTag(sig)
		if len(td) < 20 || string(td[:4]) != "XYZ " {
			return [3]float64{}, false
		}
		return [3]float64{s15Fixed16(td[8:12]), s15Fixed16(td[12:16]), s15Fixed16(td[16:20])}, true
	}
	rXYZ, okR := parseXYZ("rXYZ")
	gXYZ, okG := parseXYZ("gXYZ")
	bXYZ, okB := parseXYZ("bXYZ")
	if !okR || !okG || !okB {
		return nil
	}
	rTRC, okRT := parseICCCurveTag(getTag("rTRC"))
	gTRC, okGT := parseICCCurveTag(getTag("gTRC"))
	bTRC, okBT := parseICCCurveTag(getTag("bTRC"))
	if !okRT || !okGT || !okBT {
		return nil
	}
	mICCToD50 := mat3{
		rXYZ[0], gXYZ[0], bXYZ[0],
		rXYZ[1], gXYZ[1], bXYZ[1],
		rXYZ[2], gXYZ[2], bXYZ[2],
	}
	if _, ok := mat3Inv(mICCToD50); !ok {
		return nil
	}
	return &iccMatrixTRC{
		iccToSRGB: mat3Mul(xyzD50ToSRGBMat, mICCToD50),
		trc:       [3]iccCurve{rTRC, gTRC, bTRC},
	}
}

// linearColorEncodingFromSRGBMatrix 从ICC线性RGB到sRGB转换矩阵导出D65白点下的自定义原色编码
// 入参: iccToSRGB 线性ICC RGB到线性sRGB的3x3矩阵
// 返回: ColorEncoding 带D65白点与自定义三原色的色彩编码
func linearColorEncodingFromSRGBMatrix(iccToSRGB mat3) ColorEncoding {
	ce := defaultColorEncoding(false)
	xyzMat := mat3Mul(srgbToXYZMat, iccToSRGB)
	colXY := func(col int) XYChromaticity {
		x, y, z := xyzMat[col], xyzMat[3+col], xyzMat[6+col]
		sum := x + y + z
		if math.Abs(sum) < 1e-12 {
			return XYChromaticity{}
		}
		return XYChromaticity{X: x / sum, Y: y / sum}
	}
	ce.Primaries = PrimariesCustom
	ce.CustomRed = colXY(0)
	ce.CustomGreen = colXY(1)
	ce.CustomBlue = colXY(2)
	return ce
}

// hlgLumaWeights 根据色彩编码原色与白点计算HLG OOTF使用的线性亮度权重系数
// 入参: ce 色彩编码配置
// 返回: float64 红色亮度权重, float64 绿色亮度权重, float64 蓝色亮度权重
func hlgLumaWeights(ce ColorEncoding) (float64, float64, float64) {
	if m, ok := rgbToXYZMatrix(ce); ok {
		return m[3], m[4], m[5]
	}
	return 0.2627, 0.6780, 0.0593
}

// linearSRGBToTargetMatrix 计算从线性sRGB到目标色彩编码线性RGB空间的3x3转换矩阵
// 入参: ce 目标色彩编码配置
// 返回: mat3 线性sRGB到目标RGB转换矩阵, bool 是否需要执行色域矩阵变换
func linearSRGBToTargetMatrix(ce ColorEncoding) (mat3, bool) {
	if ce.ColorSpace == ColorSpaceGray || ce.ColorSpace == ColorSpaceUnknown || ce.ColorSpace == ColorSpaceXYB {
		return mat3{1, 0, 0, 0, 1, 0, 0, 0, 1}, false
	}
	if ce.Primaries == PrimariesSRGB && ce.WhitePoint == WhitePointD65 {
		return mat3{1, 0, 0, 0, 1, 0, 0, 0, 1}, false
	}
	mDst, ok2 := rgbToXYZMatrix(ce)
	if !ok2 {
		return mat3{1, 0, 0, 0, 1, 0, 0, 0, 1}, false
	}
	invDst, ok3 := mat3Inv(mDst)
	if !ok3 {
		return mat3{1, 0, 0, 0, 1, 0, 0, 0, 1}, false
	}
	if ce.RenderingIntent == IntentAbsolute {
		return mat3Mul(invDst, srgbToXYZMat), true
	}
	adapt := bradfordAdaptMatrix(whitePointXY(defaultColorEncoding(false)), whitePointXY(ce))
	return mat3Mul(invDst, mat3Mul(adapt, srgbToXYZMat)), true
}

// buildPowPolyTable 构建计算mul*x^gamma的512段三点拉格朗日二次插值幂函数查找表
// 入参: gamma 幂指数, mul 预乘输出缩放系数
// 返回: *powPolyTable 构建完成的高精度查找表指针
func buildPowPolyTable(gamma, mul float64) *powPolyTable {
	t := &powPolyTable{}
	for i := range powLUTExpCount {
		e := powLUTExpMin + i - 1023
		t.expScale[i] = mul * math.Pow(2.0, float64(e)*gamma)
	}
	const step = 1.0 / float64(powLUTSize)
	y0 := 1.0
	for i := range powLUTSize {
		ym := math.Pow(1.0+(float64(i)+0.5)*step, gamma)
		y1 := math.Pow(1.0+float64(i+1)*step, gamma)
		t.poly[i] = [3]float64{
			y0,
			-3.0*y0 + 4.0*ym - y1,
			2.0*y0 - 4.0*ym + 2.0*y1,
		}
		y0 = y1
	}
	for i := range pow32ExpCount {
		e := pow32ExpMin + i - 127
		t.expScale32[i] = float32(mul * math.Pow(2.0, float64(e)*gamma))
	}
	const step32 = 1.0 / float64(pow32LUTSize)
	y0 = 1.0
	for i := range pow32LUTSize {
		ym := math.Pow(1.0+(float64(i)+0.5)*step32, gamma)
		y1 := math.Pow(1.0+float64(i+1)*step32, gamma)
		t.poly32[i] = [3]float32{
			float32(y0),
			float32(-3.0*y0 + 4.0*ym - y1),
			float32(2.0*y0 - 4.0*ym + 2.0*y1),
		}
		y0 = y1
	}
	return t
}

// getSRGBOETFTable 懒初始化并返回sRGB光电传递函数1.055*x^(1/2.4)的高精度查找表
// 返回: *powPolyTable 只读查找表指针
func getSRGBOETFTable() *powPolyTable {
	srgbOETFOnce.Do(func() {
		srgbOETFTab = buildPowPolyTable(1.0/2.4, 1.055)
	})
	return srgbOETFTab
}

// getSRGBEOTFTable 懒初始化并返回sRGB电光传递函数u^2.4的高精度查找表
// 返回: *powPolyTable 只读查找表指针
func getSRGBEOTFTable() *powPolyTable {
	srgbEOTFOnce.Do(func() {
		srgbEOTFTab = buildPowPolyTable(2.4, 1.0)
	})
	return srgbEOTFTab
}

// getBT709OETFTable 懒初始化并返回BT.709光电传递函数1.099*x^0.45的高精度查找表
// 返回: *powPolyTable 只读查找表指针
func getBT709OETFTable() *powPolyTable {
	bt709OETFOnce.Do(func() {
		bt709OETFTab = buildPowPolyTable(0.45, 1.099)
	})
	return bt709OETFTab
}

// linearToSRGB 将线性光值经IEC 61966-2-1 sRGB光电传递函数转换，负值按奇对称处理
// 入参: x 线性光样本值
// 返回: float64 sRGB非线性样本值
func linearToSRGB(x float64) float64 {
	neg := x < 0
	if neg {
		x = -x
	}
	var y float64
	if x <= 0.0031308 {
		y = 12.92 * x
	} else {
		b := math.Float64bits(x)
		exp := int(b >> 52)
		if exp >= powLUTExpMin && exp <= powLUTExpMax {
			tab := getSRGBOETFTable()
			idx := (b >> powLUTFracShift) & powLUTMask
			frac := float64(b&powLUTFracMask) * powLUTFracScale
			c := &tab.poly[idx]
			y = tab.expScale[exp-powLUTExpMin]*((c[2]*frac+c[1])*frac+c[0]) - 0.055
		} else {
			y = 1.055*math.Pow(x, 1.0/2.4) - 0.055
		}
	}
	if neg {
		return -y
	}
	return y
}

// srgbToLinear 将sRGB非线性样本值经电光传递函数转换为线性光值，负值按奇对称处理
// 入参: x sRGB非线性样本值
// 返回: float64 线性光样本值
func srgbToLinear(x float64) float64 {
	neg := x < 0
	if neg {
		x = -x
	}
	var y float64
	if x <= 0.04045 {
		y = x / 12.92
	} else {
		u := (x + 0.055) / 1.055
		b := math.Float64bits(u)
		exp := int(b >> 52)
		if exp >= powLUTExpMin && exp <= powLUTExpMax {
			tab := getSRGBEOTFTable()
			idx := (b >> powLUTFracShift) & powLUTMask
			frac := float64(b&powLUTFracMask) * powLUTFracScale
			c := &tab.poly[idx]
			y = tab.expScale[exp-powLUTExpMin] * ((c[2]*frac+c[1])*frac + c[0])
		} else {
			y = math.Pow(u, 2.4)
		}
	}
	if neg {
		return -y
	}
	return y
}

// linearTo709 将线性光值经ITU-R BT.709光电传递函数转换为非线性值
// 入参: x 线性光样本值
// 返回: float64 BT.709非线性样本值
func linearTo709(x float64) float64 {
	if x < 0.018 {
		return 4.5 * x
	}
	b := math.Float64bits(x)
	exp := int(b >> 52)
	if exp >= powLUTExpMin && exp <= powLUTExpMax {
		tab := getBT709OETFTable()
		idx := (b >> powLUTFracShift) & powLUTMask
		frac := float64(b&powLUTFracMask) * powLUTFracScale
		c := &tab.poly[idx]
		return tab.expScale[exp-powLUTExpMin]*((c[2]*frac+c[1])*frac+c[0]) - 0.099
	}
	return 1.099*math.Pow(x, 0.45) - 0.099
}

// linearToSRGBRange 对单精度切片区间执行纯32位查表sRGB光电传递函数转换
// 入参: plane 待就地转换的单精度切片区间, tab 预计算多项式查找表
func linearToSRGBRange(plane []float32, tab *powPolyTable) {
	expScale := &tab.expScale32
	poly := &tab.poly32
	for i, v := range plane {
		bits32 := math.Float32bits(v)
		sign := bits32 & 0x80000000
		ab := bits32 & 0x7fffffff
		x := math.Float32frombits(ab)
		var y float32
		if x <= 0.0031308 {
			y = 12.92 * x
		} else {
			exp := int(ab >> 23)
			if uint(exp-pow32ExpMin) < pow32ExpCount {
				idx := (ab >> pow32LUTFracShift) & pow32LUTMask
				frac := float32(ab&pow32LUTFracMask) * pow32LUTFracScale
				c := &poly[idx]
				y = expScale[exp-pow32ExpMin]*((c[2]*frac+c[1])*frac+c[0]) - 0.055
			} else {
				y = float32(1.055*math.Pow(float64(x), 1.0/2.4) - 0.055)
			}
		}
		if sign != 0 {
			y = -y
		}
		plane[i] = y
	}
}

// linearToSRGBSlice 批量就地对单精度浮点平面执行SIMD加速的IEC 61966-2-1 sRGB光电传递函数转换
// 入参: plane 待就地转换的线性光浮点切片
func linearToSRGBSlice(plane []float32) {
	n := len(plane)
	if n == 0 {
		return
	}
	nw := runtime.GOMAXPROCS(0)
	if nw <= 1 || n < 262144 {
		args := srgbSliceArgs{plane: &plane[0], n: int64(n)}
		srgbOETFSliceSIMD(&args)
		return
	}
	if nw > 8 {
		nw = 8
	}
	if maxW := n / 131072; nw > maxW {
		nw = maxW
	}
	runWorkerSlots(nw, func(w int) {
		s := w * n / nw
		e := (w + 1) * n / nw
		args := srgbSliceArgs{plane: &plane[s], n: int64(e - s)}
		srgbOETFSliceSIMD(&args)
	})
}

// srgbToLinearRange 对单精度切片区间执行纯32位查表sRGB电光传递函数转换
// 入参: plane 待就地转换的单精度切片区间, tab 预计算多项式查找表
func srgbToLinearRange(plane []float32, tab *powPolyTable) {
	const (
		inv1292 = float32(1.0 / 12.92)
		inv1055 = float32(1.0 / 1.055)
	)
	expScale := &tab.expScale32
	poly := &tab.poly32
	for i, v := range plane {
		bits32 := math.Float32bits(v)
		sign := bits32 & 0x80000000
		ab := bits32 & 0x7fffffff
		x := math.Float32frombits(ab)
		var y float32
		if x <= 0.04045 {
			y = x * inv1292
		} else {
			u := (x + 0.055) * inv1055
			ub := math.Float32bits(u)
			exp := int(ub >> 23)
			if uint(exp-pow32ExpMin) < pow32ExpCount {
				idx := (ub >> pow32LUTFracShift) & pow32LUTMask
				frac := float32(ub&pow32LUTFracMask) * pow32LUTFracScale
				c := &poly[idx]
				y = expScale[exp-pow32ExpMin] * ((c[2]*frac+c[1])*frac + c[0])
			} else {
				y = float32(math.Pow(float64(u), 2.4))
			}
		}
		if sign != 0 {
			y = -y
		}
		plane[i] = y
	}
}

// srgbToLinearSlice 批量就地对单精度浮点平面执行SIMD加速的sRGB电光传递函数转换
// 入参: plane 待就地转换的sRGB非线性浮点切片
func srgbToLinearSlice(plane []float32) {
	n := len(plane)
	if n == 0 {
		return
	}
	nw := runtime.GOMAXPROCS(0)
	if nw <= 1 || n < 262144 {
		args := srgbSliceArgs{plane: &plane[0], n: int64(n)}
		srgbEOTFSliceSIMD(&args)
		return
	}
	if nw > 8 {
		nw = 8
	}
	if maxW := n / 131072; nw > maxW {
		nw = maxW
	}
	runWorkerSlots(nw, func(w int) {
		s := w * n / nw
		e := (w + 1) * n / nw
		args := srgbSliceArgs{plane: &plane[s], n: int64(e - s)}
		srgbEOTFSliceSIMD(&args)
	})
}

// linearTo709Range 对单精度切片区间执行纯32位查表ITU-R BT.709光电传递函数转换
// 入参: plane 待就地转换的单精度切片区间, tab 预计算多项式查找表
func linearTo709Range(plane []float32, tab *powPolyTable) {
	expScale := &tab.expScale32
	poly := &tab.poly32
	for i, x := range plane {
		if x < 0.018 {
			plane[i] = 4.5 * x
			continue
		}
		b := math.Float32bits(x)
		exp := int((b >> 23) & 0xff)
		if (b&0x80000000) == 0 && uint(exp-pow32ExpMin) < pow32ExpCount {
			idx := (b >> pow32LUTFracShift) & pow32LUTMask
			frac := float32(b&pow32LUTFracMask) * pow32LUTFracScale
			c := &poly[idx]
			plane[i] = expScale[exp-pow32ExpMin]*((c[2]*frac+c[1])*frac+c[0]) - 0.099
		} else {
			plane[i] = float32(1.099*math.Pow(float64(x), 0.45) - 0.099)
		}
	}
}

// linearTo709Slice 批量就地对单精度浮点平面执行多核ITU-R BT.709光电传递函数转换
// 入参: plane 待就地转换的线性光浮点切片
func linearTo709Slice(plane []float32) {
	n := len(plane)
	if n == 0 {
		return
	}
	tab := getBT709OETFTable()
	nw := runtime.GOMAXPROCS(0)
	if nw <= 1 || n < 65536 {
		linearTo709Range(plane, tab)
		return
	}
	if maxW := n / 32768; nw > maxW {
		nw = maxW
	}
	runWorkerSlots(nw, func(w int) {
		s := w * n / nw
		e := (w + 1) * n / nw
		linearTo709Range(plane[s:e], tab)
	})
}

// linearToPQ 将相对线性光值按目标亮度经ITU-R BT.2100 PQ逆电光函数转换
// 入参: x 相对线性光样本值, intensityTarget 目标峰值亮度（尼特）
// 返回: float64 PQ非线性样本值
func linearToPQ(x, intensityTarget float64) float64 {
	if x < 0 {
		return -linearToPQ(-x, intensityTarget)
	}
	if x == 0 || math.IsNaN(x) {
		return 0
	}
	if math.IsInf(x, 1) {
		return 1.0
	}
	l := x * intensityTarget / 10000.0
	if l <= 0 {
		return 0
	}
	if math.IsInf(l, 1) {
		return 1.0
	}
	const (
		m1 = 2610.0 / 16384.0
		m2 = 2523.0 / 32.0
		c1 = 3424.0 / 4096.0
		c2 = 2413.0 / 128.0
		c3 = 2392.0 / 128.0
	)
	lm1 := math.Pow(l, m1)
	return math.Pow((c1+c2*lm1)/(1.0+c3*lm1), m2)
}

// linearToHLGChannel 对单通道场景线性光值执行ITU-R BT.2100 HLG光电传递函数
// 入参: x 场景线性光样本值
// 返回: float64 HLG非线性样本值
func linearToHLGChannel(x float64) float64 {
	if x < 0 {
		return -linearToHLGChannel(-x)
	}
	if x <= 1.0/12.0 {
		return math.Sqrt(3.0 * x)
	}
	return hlgA*math.Log(12.0*x-hlgB) + hlgC
}

// getFastLogExpTable 懒初始化并返回双精度256桶对数与指数查表只读实例
// 返回: *fastLogExpTable 只读查表指针
func getFastLogExpTable() *fastLogExpTable {
	fastLogExpOnce.Do(func() {
		t := &fastLogExpTable{}
		for i := range 256 {
			c := 1.0 + (float64(i)+0.5)*(1.0/256.0)
			t.invC[i] = 1.0 / c
			t.log2C[i] = math.Log2(c)
			t.exp2Tab[i] = math.Exp2(float64(i) * (1.0 / 256.0))
		}
		fastLogExpTab = t
	})
	return fastLogExpTab
}

// fastLog2PosF64 以256桶倒数查表与6阶无除法多项式计算正双精度数的以2为底对数
// 入参: x 正双精度输入值, tab 只读对数指数查找表
// 返回: float64 满精度近似log2(x)
func fastLog2PosF64(x float64, tab *fastLogExpTable) float64 {
	ub := math.Float64bits(x)
	expRaw := int((ub >> 52) & 0x7ff)
	if expRaw == 0 || expRaw == 0x7ff {
		return math.Log2(x)
	}
	idx := (ub >> 44) & 0xff
	m := math.Float64frombits((ub & 0x000fffffffffffff) | 0x3ff0000000000000)
	d := m*tab.invC[idx] - 1.0
	const invLn2 = 1.0 / math.Ln2
	p := ((((((-1.0/6.0)*d+0.2)*d-0.25)*d+(1.0/3.0))*d-0.5)*d + 1.0) * d * invLn2
	return float64(expRaw-1023) + tab.log2C[idx] + p
}

// fastExp2F64 以256桶查表与5阶泰勒多项式计算双精度以2为底指数值
// 入参: z 双精度指数输入, tab 只读对数指数查找表
// 返回: float64 满精度近似2^z
func fastExp2F64(z float64, tab *fastLogExpTable) float64 {
	if !(z >= -1000.0 && z <= 1000.0) {
		return math.Exp2(z)
	}
	t := z * 256.0
	var k int
	if t >= 0 {
		k = int(t + 0.5)
	} else {
		k = int(t - 0.5)
	}
	r := z - float64(k)*(1.0/256.0)
	n := k >> 8
	idx := k & 255
	const (
		c1 = math.Ln2
		c2 = math.Ln2 * math.Ln2 / 2.0
		c3 = math.Ln2 * math.Ln2 * math.Ln2 / 6.0
		c4 = math.Ln2 * math.Ln2 * math.Ln2 * math.Ln2 / 24.0
		c5 = math.Ln2 * math.Ln2 * math.Ln2 * math.Ln2 * math.Ln2 / 120.0
	)
	poly := ((((c5*r+c4)*r+c3)*r+c2)*r+c1)*r + 1.0
	scale := math.Float64frombits(uint64(n+1023) << 52)
	return scale * tab.exp2Tab[idx] * poly
}

// f64ExactToF32 执行Ziv中点防卫检验以判断近似双精度值舍入到单精度是否保证0ULP精确一致
// 入参: y 近似双精度计算结果, guard 距离单精度舍入中点的双精度ULP安全边界宽度
// 返回: float32 保证精确的单精度结果, bool 是否通过0ULP安全检验
func f64ExactToF32(y float64, guard uint64) (float32, bool) {
	ub := math.Float64bits(y)
	exp := (ub >> 52) & 0x7ff
	if exp <= 1023-125 || exp >= 1023+127 {
		return 0, false
	}
	low29 := ub & 0x1fffffff
	if low29-(0x10000000-guard) <= 2*guard {
		return 0, false
	}
	return float32(y), true
}

// parallelRangeColor 将一维像素区间按parallelRows或指定并发度分片并行执行
// 入参: n 总像素数, workers 指定并发度（<=0时自动接入parallelRows调度）, fn 处理闭开像素区间[s,e)的工作函数
func parallelRangeColor(n, workers int, fn func(s, e int)) {
	if n <= 0 {
		return
	}
	if workers <= 0 {
		const chunk = 1024
		blocks := (n + chunk - 1) / chunk
		parallelRows(chunk, blocks, func(b0, b1 int) {
			s := b0 * chunk
			e := min(b1*chunk, n)
			if s < e {
				fn(s, e)
			}
		})
		return
	}
	nw := normalizeWorkers(workers)
	if nw <= 1 || n < 65536 {
		fn(0, n)
		return
	}
	if maxW := n / 32768; nw > maxW {
		nw = maxW
	}
	runWorkerSlots(nw, func(w int) {
		s := w * n / nw
		e := (w + 1) * n / nw
		fn(s, e)
	})
}

// linearToPQFastF32 使用查表多项式与Ziv0ULP检验将单精度线性光样本精确转换为PQ编码值
// 入参: v 单精度线性光样本, it 目标峰值亮度（尼特）, tab 只读对数指数查找表
// 返回: float32 与float32(linearToPQ(float64(v),it))逐比特0ULP一致的结果
func linearToPQFastF32(v float32, it float64, tab *fastLogExpTable) float32 {
	x := float64(v)
	if x == 0 || math.IsNaN(x) {
		return 0
	}
	neg := x < 0
	if neg {
		x = -x
	}
	l := x * it / 10000.0
	if !(l > 1e-30 && l < 1e20) {
		return float32(linearToPQ(float64(v), it))
	}
	const (
		m1 = 2610.0 / 16384.0
		m2 = 2523.0 / 32.0
		c1 = 3424.0 / 4096.0
		c2 = 2413.0 / 128.0
		c3 = 2392.0 / 128.0
	)
	lm1 := fastExp2F64(m1*fastLog2PosF64(l, tab), tab)
	y := fastExp2F64(m2*fastLog2PosF64((c1+c2*lm1)/(1.0+c3*lm1), tab), tab)
	if res, ok := f64ExactToF32(y, 0x10000); ok {
		if neg {
			return -res
		}
		return res
	}
	return float32(linearToPQ(float64(v), it))
}

// pqToLinearFastF32 使用查表多项式与Ziv0ULP检验将单精度PQ编码值精确转换为线性光样本
// 入参: v 单精度PQ样本, it 目标峰值亮度（尼特）, tab 只读对数指数查找表
// 返回: float32 与float32(pqToLinear(float64(v),it))逐比特0ULP一致的结果
func pqToLinearFastF32(v float32, it float64, tab *fastLogExpTable) float32 {
	x := float64(v)
	if x == 0 || math.IsNaN(x) {
		return 0
	}
	neg := x < 0
	if neg {
		x = -x
	}
	if x >= 1.0 {
		res := float32(10000.0 / it)
		if neg {
			return -res
		}
		return res
	}
	if x <= 6.72e-7 {
		return float32(pqToLinear(float64(v), it))
	}
	const (
		invM1 = 16384.0 / 2610.0
		invM2 = 32.0 / 2523.0
		c1    = 3424.0 / 4096.0
		c2    = 2413.0 / 128.0
		c3    = 2392.0 / 128.0
	)
	xp := fastExp2F64(invM2*fastLog2PosF64(x, tab), tab)
	num := xp - c1
	den := c2 - c3*xp
	if num <= 1e-4 || den <= 1e-4 {
		return float32(pqToLinear(float64(v), it))
	}
	y := fastExp2F64(invM1*fastLog2PosF64(num/den, tab), tab) * 10000.0 / it
	guard := uint64(0x10000)
	if num < 1e-2 {
		guard = 0x100000
	}
	if res, ok := f64ExactToF32(y, guard); ok {
		if neg {
			return -res
		}
		return res
	}
	return float32(pqToLinear(float64(v), it))
}

// linearToHLGChannelFast 使用查表对数计算单通道HLG光电传递函数近似值
// 入参: x 场景线性光样本值, tab 只读对数指数查找表
// 返回: float64 近似HLG非线性样本值
func linearToHLGChannelFast(x float64, tab *fastLogExpTable) float64 {
	if x < 0 {
		return -linearToHLGChannelFast(-x, tab)
	}
	if x <= 1.0/12.0 {
		return math.Sqrt(3.0 * x)
	}
	return hlgA*(fastLog2PosF64(12.0*x-hlgB, tab)*math.Ln2) + hlgC
}

// hlgChannelToSceneFast 使用查表指数计算单通道HLG逆光电传递函数近似值
// 入参: x HLG非线性样本值, tab 只读对数指数查找表
// 返回: float64 近似场景线性光样本值
func hlgChannelToSceneFast(x float64, tab *fastLogExpTable) float64 {
	if x < 0 {
		return -hlgChannelToSceneFast(-x, tab)
	}
	if x <= 0.5 {
		return x * x / 3.0
	}
	const invLn2 = 1.0 / math.Ln2
	return (fastExp2F64(((x-hlgC)/hlgA)*invLn2, tab) + hlgB) / 12.0
}

// applyTransferOETFPlane 对单个通道平面就地应用非HLG光电传递函数或伽马编码
// 入参: plane 待就地转换的单精度平面切片, ce 目标色彩编码配置, it 目标峰值亮度（尼特）
func applyTransferOETFPlane(plane []float32, ce ColorEncoding, it float64) {
	n := len(plane)
	if n == 0 {
		return
	}
	if ce.HaveGamma {
		gExp := ce.Gamma
		if gExp <= 0 {
			return
		}
		tab := getFastLogExpTable()
		parallelRangeColor(n, 0, func(s, e int) {
			seg := plane[s:e]
			for i, v := range seg {
				fv := float64(v)
				if fv == 0 || math.IsNaN(fv) || math.IsInf(fv, 0) {
					if fv < 0 {
						seg[i] = float32(-math.Pow(-fv, gExp))
					} else {
						seg[i] = float32(math.Pow(fv, gExp))
					}
					continue
				}
				neg := fv < 0
				afv := fv
				if neg {
					afv = -afv
				}
				y := fastExp2F64(gExp*fastLog2PosF64(afv, tab), tab)
				if res, ok := f64ExactToF32(y, 0x10000); ok {
					if neg {
						seg[i] = -res
					} else {
						seg[i] = res
					}
				} else if neg {
					seg[i] = float32(-math.Pow(afv, gExp))
				} else {
					seg[i] = float32(math.Pow(afv, gExp))
				}
			}
		})
		return
	}
	switch ce.TransferFunction {
	case TransferSRGB:
		linearToSRGBSlice(plane)
	case Transfer709:
		linearTo709Slice(plane)
	case TransferPQ:
		tab := getFastLogExpTable()
		parallelRangeColor(n, 0, func(s, e int) {
			seg := plane[s:e]
			for i, v := range seg {
				seg[i] = linearToPQFastF32(v, it, tab)
			}
		})
	case TransferDCI:
		const inv26 = 1.0 / 2.6
		tab := getFastLogExpTable()
		parallelRangeColor(n, 0, func(s, e int) {
			seg := plane[s:e]
			for i, v := range seg {
				fv := float64(v)
				if fv == 0 || math.IsNaN(fv) || math.IsInf(fv, 0) {
					if fv < 0 {
						seg[i] = float32(-math.Pow(-fv, inv26))
					} else {
						seg[i] = float32(math.Pow(fv, inv26))
					}
					continue
				}
				neg := fv < 0
				afv := fv
				if neg {
					afv = -afv
				}
				y := fastExp2F64(inv26*fastLog2PosF64(afv, tab), tab)
				if res, ok := f64ExactToF32(y, 0x10000); ok {
					if neg {
						seg[i] = -res
					} else {
						seg[i] = res
					}
				} else if neg {
					seg[i] = float32(-math.Pow(afv, inv26))
				} else {
					seg[i] = float32(math.Pow(afv, inv26))
				}
			}
		})
	}
}

// applyTransferOETF 按色彩编码配置对线性光平面就地应用目标光电传递函数或伽马编码
// 入参: rPlane 红色或灰度通道平面, gPlane 绿色通道平面（灰度时可为nil）, bPlane 蓝色通道平面（灰度时可为nil）, ce 目标色彩编码配置, intensityTarget 目标峰值亮度（尼特）
func applyTransferOETF(rPlane, gPlane, bPlane []float32, ce ColorEncoding, intensityTarget float32) {
	if ce.WantICC || ce.ColorSpace == ColorSpaceXYB || ce.ColorSpace == ColorSpaceUnknown {
		return
	}
	if !ce.HaveGamma && (ce.TransferFunction == TransferLinear || ce.TransferFunction == TransferUnknown) {
		return
	}
	it := float64(intensityTarget)
	if it <= 0 {
		if !ce.HaveGamma {
			switch ce.TransferFunction {
			case TransferPQ:
				it = 10000.0
			case TransferHLG:
				it = 1000.0
			default:
				it = 255.0
			}
		} else {
			it = 255.0
		}
	}
	n := len(rPlane)
	if !ce.HaveGamma && ce.TransferFunction == TransferHLG {
		gamma := 1.2 * math.Pow(1.111, math.Log2(it/1000.0))
		invGamma := 1.0 / gamma
		expM1 := invGamma - 1.0
		tab := getFastLogExpTable()
		if gPlane != nil && bPlane != nil {
			wr, wg, wb := hlgLumaWeights(ce)
			parallelRangeColor(n, 0, func(s, e int) {
				for i := s; i < e; i++ {
					r := float64(rPlane[i])
					g := float64(gPlane[i])
					b := float64(bPlane[i])
					y := wr*r + wg*g + wb*b
					if y > 1e-12 {
						sc := fastExp2F64(expM1*fastLog2PosF64(y, tab), tab)
						if invGamma < 1.0 && sc > 1e6 {
							sc = 1e6
						}
						hr := linearToHLGChannelFast(r*sc, tab)
						hg := linearToHLGChannelFast(g*sc, tab)
						hb := linearToHLGChannelFast(b*sc, tab)
						rOut, rOK := f64ExactToF32(hr, 0x10000)
						gOut, gOK := f64ExactToF32(hg, 0x10000)
						bOut, bOK := f64ExactToF32(hb, 0x10000)
						if rOK && gOK && bOK {
							rPlane[i], gPlane[i], bPlane[i] = rOut, gOut, bOut
							continue
						}
						scExact := math.Pow(y, expM1)
						if invGamma < 1.0 && scExact > 1e6 {
							scExact = 1e6
						}
						rPlane[i] = float32(linearToHLGChannel(r * scExact))
						gPlane[i] = float32(linearToHLGChannel(g * scExact))
						bPlane[i] = float32(linearToHLGChannel(b * scExact))
					} else {
						rPlane[i], gPlane[i], bPlane[i] = 0, 0, 0
					}
				}
			})
			return
		}
		parallelRangeColor(n, 0, func(s, e int) {
			for i := s; i < e; i++ {
				v := float64(rPlane[i])
				if v > 1e-12 {
					lv := fastExp2F64(invGamma*fastLog2PosF64(v, tab), tab)
					hv := linearToHLGChannelFast(lv, tab)
					if out, ok := f64ExactToF32(hv, 0x10000); ok {
						rPlane[i] = out
						continue
					}
					rPlane[i] = float32(linearToHLGChannel(math.Pow(v, invGamma)))
				} else {
					rPlane[i] = 0
				}
			}
		})
		return
	}
	if gPlane != nil && bPlane != nil && n >= 16384 && runtime.GOMAXPROCS(0) > 1 {
		pls := [3][]float32{rPlane, gPlane, bPlane}
		runWorkerSlots(3, func(c int) {
			applyTransferOETFPlane(pls[c], ce, it)
		})
		return
	}
	applyTransferOETFPlane(rPlane, ce, it)
	applyTransferOETFPlane(gPlane, ce, it)
	applyTransferOETFPlane(bPlane, ce, it)
}

// prepareXYBRowArgs 预计算XYB转线性sRGB SIMD内核所需的立方根偏置与缩放逆矩阵参数
// 入参: oim Opsin逆矩阵与偏置参数, intensityTarget 目标峰值亮度（尼特）
// 返回: xybRowArgs 预计算完成的SIMD行参数
func prepareXYBRowArgs(oim OpsinInverseMatrix, intensityTarget float32) xybRowArgs {
	if oim == (OpsinInverseMatrix{}) {
		oim = defaultOpsinInverseMatrix
	}
	it := float64(intensityTarget)
	if it <= 0 {
		it = 255.0
	}
	itScale := 255.0 / it
	base := xybRowArgs{
		cb: [3]float32{
			float32(math.Cbrt(float64(oim.OpsinBias[0]))),
			float32(math.Cbrt(float64(oim.OpsinBias[1]))),
			float32(math.Cbrt(float64(oim.OpsinBias[2]))),
		},
		bias: oim.OpsinBias,
	}
	for i := range 9 {
		base.mat[i] = float32(float64(oim.Matrix[i]) * itScale)
	}
	return base
}

// xybToLinearSRGB 使用SIMD与多核分片将XYB三通道平面经Opsin逆矩阵就地转换为线性sRGB平面
// 入参: xPlane 输入X及输出R平面, yPlane 输入Y及输出G平面, bPlane 输入B及输出B平面, oim Opsin逆矩阵与偏置参数, intensityTarget 目标峰值亮度（尼特）
func xybToLinearSRGB(xPlane, yPlane, bPlane []float32, oim OpsinInverseMatrix, intensityTarget float32) {
	n := len(xPlane)
	if n == 0 {
		return
	}
	base := prepareXYBRowArgs(oim, intensityTarget)
	nw := runtime.GOMAXPROCS(0)
	if nw <= 1 || n < 65536 {
		base.x = &xPlane[0]
		base.y = &yPlane[0]
		base.b = &bPlane[0]
		base.n = int64(n)
		xybToLinearSRGBSIMD(&base)
		return
	}
	if maxW := n / 32768; nw > maxW {
		nw = maxW
	}
	runWorkerSlots(nw, func(w int) {
		s := (w * n / nw) &^ 7
		e := ((w + 1) * n / nw) &^ 7
		if w == nw-1 {
			e = n
		}
		args := base
		args.x = &xPlane[s]
		args.y = &yPlane[s]
		args.b = &bPlane[s]
		args.n = int64(e - s)
		xybToLinearSRGBSIMD(&args)
	})
}

// applyMat3Planes 使用多核分片与双精度SIMD就地对三通道浮点平面执行3x3广色域矩阵乘
// 入参: r 红通道平面, g 绿通道平面, b 蓝通道平面, m 3x3双精度变换矩阵
func applyMat3Planes(r, g, b []float32, m mat3) {
	n := len(r)
	if n == 0 || len(g) < n || len(b) < n {
		return
	}
	base := mat3RowArgs{mat: [9]float64(m)}
	nw := runtime.GOMAXPROCS(0)
	if nw <= 1 || n < 65536 {
		base.r = &r[0]
		base.g = &g[0]
		base.b = &b[0]
		base.n = int64(n)
		applyMat3RowSIMD(&base)
		return
	}
	if maxW := n / 32768; nw > maxW {
		nw = maxW
	}
	runWorkerSlots(nw, func(w int) {
		s := (w * n / nw) &^ 7
		e := ((w + 1) * n / nw) &^ 7
		if w == nw-1 {
			e = n
		}
		args := base
		args.r = &r[s]
		args.g = &g[s]
		args.b = &b[s]
		args.n = int64(e - s)
		applyMat3RowSIMD(&args)
	})
}

// mergeLinearGrayPlanes 使用多核分片与双精度SIMD将线性RGB三通道就地合并至首通道灰度
// 入参: r 输入红通道及输出灰度平面, g 绿通道平面, b 蓝通道平面
func mergeLinearGrayPlanes(r, g, b []float32) {
	n := len(r)
	if n == 0 || len(g) < n || len(b) < n {
		return
	}
	nw := runtime.GOMAXPROCS(0)
	if nw <= 1 || n < 65536 {
		a := mergeLinearGrayArgs{r: &r[0], g: &g[0], b: &b[0], n: int64(n)}
		mergeLinearGrayRowSIMD(&a)
		return
	}
	if maxW := n / 32768; nw > maxW {
		nw = maxW
	}
	runWorkerSlots(nw, func(w int) {
		s := (w * n / nw) &^ 7
		e := ((w + 1) * n / nw) &^ 7
		if w == nw-1 {
			e = n
		}
		args := mergeLinearGrayArgs{r: &r[s], g: &g[s], b: &b[s], n: int64(e - s)}
		mergeLinearGrayRowSIMD(&args)
	})
}

// xybToSRGBRangeFused 在单趟寄存器融合SIMD内核中将切片区间从XYB就地转换为sRGB（或灰度sRGB）
// 入参: xPlane 输入X及输出R或灰度切片, yPlane 输入Y及输出G切片, bPlane 输入B及输出B切片, toGray 是否合并为灰度, base 预计算的XYB行参数
func xybToSRGBRangeFused(xPlane, yPlane, bPlane []float32, toGray bool, base xybRowArgs) {
	n := len(xPlane)
	if n == 0 {
		return
	}
	if !toGray {
		a := base
		a.x = &xPlane[0]
		a.y = &yPlane[0]
		a.b = &bPlane[0]
		a.n = int64(n)
		xybToSRGBFusedSIMD(&a)
		return
	}
	const chunk = 2048
	for off := 0; off < n; off += chunk {
		cnt := min(chunk, n-off)
		a := base
		a.x = &xPlane[off]
		a.y = &yPlane[off]
		a.b = &bPlane[off]
		a.n = int64(cnt)
		xybToLinearSRGBSIMD(&a)
		ga := mergeLinearGrayArgs{r: &xPlane[off], g: &yPlane[off], b: &bPlane[off], n: int64(cnt)}
		mergeLinearGrayRowSIMD(&ga)
		sa := srgbSliceArgs{plane: &xPlane[off], n: int64(cnt)}
		srgbOETFSliceSIMD(&sa)
	}
}

// xybToSRGBPlanesFused 使用多核L1分块单趟融合将XYB平面就地转换为sRGB（或灰度sRGB）平面
// 入参: xPlane 输入X及输出R或灰度平面, yPlane 输入Y及输出G平面, bPlane 输入B及输出B平面, toGray 是否合并为灰度输出, oim Opsin逆矩阵与偏置参数, intensityTarget 目标峰值亮度（尼特）
func xybToSRGBPlanesFused(xPlane, yPlane, bPlane []float32, toGray bool, oim OpsinInverseMatrix, intensityTarget float32) {
	n := len(xPlane)
	if n == 0 || len(yPlane) < n || len(bPlane) < n {
		return
	}
	base := prepareXYBRowArgs(oim, intensityTarget)
	nw := runtime.GOMAXPROCS(0)
	if nw <= 1 || n < 65536 {
		xybToSRGBRangeFused(xPlane, yPlane, bPlane, toGray, base)
		return
	}
	if maxW := n / 32768; nw > maxW {
		nw = maxW
	}
	runWorkerSlots(nw, func(w int) {
		s := (w * n / nw) &^ 7
		e := ((w + 1) * n / nw) &^ 7
		if w == nw-1 {
			e = n
		}
		xybToSRGBRangeFused(xPlane[s:e], yPlane[s:e], bPlane[s:e], toGray, base)
	})
}

// prepareLinearSRGBToXYBArgs 预计算线性sRGB至XYB双精度SIMD转换所需的缩放矩阵、偏置与立方根偏置参数
// 入参: oim Opsin逆矩阵与偏置参数, intensityTarget 目标峰值亮度（尼特）
// 返回: linearSRGBToXYBArgs 填充完矩阵与偏置常量的参数结构
func prepareLinearSRGBToXYBArgs(oim OpsinInverseMatrix, intensityTarget float32) linearSRGBToXYBArgs {
	it := float64(intensityTarget)
	if it <= 0 {
		it = 255.0
	}
	scale := it / 255.0
	if oim == (OpsinInverseMatrix{}) {
		oim = defaultOpsinInverseMatrix
	}
	m := forwardOpsinMatrix
	if oim.Matrix != defaultOpsinInverseMatrix.Matrix {
		var customM mat3
		for i := range 9 {
			customM[i] = float64(oim.Matrix[i])
		}
		if inv, ok := mat3Inv(customM); ok {
			m = inv
		}
	}
	var base linearSRGBToXYBArgs
	for i := range 9 {
		base.mat[i] = m[i] * scale
	}
	base.bias = [3]float64{
		float64(oim.OpsinBias[0]),
		float64(oim.OpsinBias[1]),
		float64(oim.OpsinBias[2]),
	}
	base.cb = [3]float64{
		math.Cbrt(base.bias[0]),
		math.Cbrt(base.bias[1]),
		math.Cbrt(base.bias[2]),
	}
	return base
}

// linearSRGBToXYBInto 使用SIMD与可选多核分片将线性sRGB三通道平面正向转换为XYB并写入指定输出平面（支持就地转换）
// 入参: rPlane 线性红色平面, gPlane 线性绿色平面, bPlane 线性蓝色平面, xOut 输出X平面, yOut 输出Y平面, bOut 输出B平面, oim Opsin逆矩阵与偏置参数, intensityTarget 目标峰值亮度（尼特）, workers 并发工作Goroutine数量（<=0按GOMAXPROCS自动选择）
func linearSRGBToXYBInto(rPlane, gPlane, bPlane, xOut, yOut, bOut []float32, oim OpsinInverseMatrix, intensityTarget float32, workers int) {
	n := len(rPlane)
	if n == 0 {
		return
	}
	_ = gPlane[n-1]
	_ = bPlane[n-1]
	_ = xOut[n-1]
	_ = yOut[n-1]
	_ = bOut[n-1]
	base := prepareLinearSRGBToXYBArgs(oim, intensityTarget)
	nw := normalizeWorkers(workers)
	if nw <= 1 || n < 32768 {
		base.r = &rPlane[0]
		base.g = &gPlane[0]
		base.b = &bPlane[0]
		base.xOut = &xOut[0]
		base.yOut = &yOut[0]
		base.bOut = &bOut[0]
		base.n = int64(n)
		linearSRGBToXYBSIMD(&base)
		return
	}
	if maxW := n / 16384; nw > maxW {
		nw = maxW
	}
	runWorkerSlots(nw, func(w int) {
		s := int(int64(w)*int64(n)/int64(nw)) &^ 15
		e := int(int64(w+1)*int64(n)/int64(nw)) &^ 15
		if w == nw-1 {
			e = n
		}
		a := base
		a.r = &rPlane[s]
		a.g = &gPlane[s]
		a.b = &bPlane[s]
		a.xOut = &xOut[s]
		a.yOut = &yOut[s]
		a.bOut = &bOut[s]
		a.n = int64(e - s)
		linearSRGBToXYBSIMD(&a)
	})
}

// linearSRGBToXYB 使用指定Opsin逆矩阵的逆阵与偏置将线性sRGB三通道平面正向转换为XYB色彩空间平面
// 入参: rPlane 线性红色平面, gPlane 线性绿色平面, bPlane 线性蓝色平面, oim Opsin逆矩阵与偏置参数, intensityTarget 目标峰值亮度（尼特）
// 返回: []float32 X通道平面, []float32 Y通道平面, []float32 B通道平面
func linearSRGBToXYB(rPlane, gPlane, bPlane []float32, oim OpsinInverseMatrix, intensityTarget float32) (xPlane, yPlane, bOut []float32) {
	n := len(rPlane)
	xPlane = make([]float32, n)
	yPlane = make([]float32, n)
	bOut = make([]float32, n)
	linearSRGBToXYBInto(rPlane, gPlane, bPlane, xPlane, yPlane, bOut, oim, intensityTarget, 0)
	return xPlane, yPlane, bOut
}

// rgbToYCbCrWorkers 使用SIMD与指定并发度将R、G、B浮点平面转换为JXL内部使用的Cb、Y、Cr平面
// 入参: rPlane 红色平面, gPlane 绿色平面, bPlane 蓝色平面, workers 并发工作Goroutine数量（<=0按GOMAXPROCS自动选择）
// 返回: []float32 Cb通道平面, []float32 Y通道平面, []float32 Cr通道平面
func rgbToYCbCrWorkers(rPlane, gPlane, bPlane []float32, workers int) (cbPlane, yPlane, crPlane []float32) {
	n := len(rPlane)
	cbPlane = make([]float32, n)
	yPlane = make([]float32, n)
	crPlane = make([]float32, n)
	if n == 0 {
		return cbPlane, yPlane, crPlane
	}
	_ = gPlane[n-1]
	_ = bPlane[n-1]
	nw := normalizeWorkers(workers)
	if nw <= 1 || n < 65536 {
		args := rgbToYCbCrArgs{r: &rPlane[0], g: &gPlane[0], b: &bPlane[0], cb: &cbPlane[0], y: &yPlane[0], cr: &crPlane[0], n: int64(n)}
		rgbToYCbCrSIMD(&args)
		return cbPlane, yPlane, crPlane
	}
	if maxW := n / 32768; nw > maxW {
		nw = maxW
	}
	runWorkerSlots(nw, func(w int) {
		s := int(int64(w)*int64(n)/int64(nw)) &^ 15
		e := int(int64(w+1)*int64(n)/int64(nw)) &^ 15
		if w == nw-1 {
			e = n
		}
		args := rgbToYCbCrArgs{r: &rPlane[s], g: &gPlane[s], b: &bPlane[s], cb: &cbPlane[s], y: &yPlane[s], cr: &crPlane[s], n: int64(e - s)}
		rgbToYCbCrSIMD(&args)
	})
	return cbPlane, yPlane, crPlane
}

// rgbToYCbCr 使用SIMD与多核分片将R、G、B浮点平面转换为JXL内部使用的Cb、Y、Cr平面
// 入参: rPlane 红色平面, gPlane 绿色平面, bPlane 蓝色平面
// 返回: []float32 Cb通道平面, []float32 Y通道平面, []float32 Cr通道平面
func rgbToYCbCr(rPlane, gPlane, bPlane []float32) (cbPlane, yPlane, crPlane []float32) {
	return rgbToYCbCrWorkers(rPlane, gPlane, bPlane, 0)
}

// ycbcrToRGB 使用SIMD与多核分片将JXL内部Cb、Y、Cr平面就地转换为R、G、B平面
// 入参: cbPlane 输入Cb及输出R平面, yPlane 输入Y及输出G平面, crPlane 输入Cr及输出B平面
func ycbcrToRGB(cbPlane, yPlane, crPlane []float32) {
	n := len(yPlane)
	if n == 0 {
		return
	}
	_ = cbPlane[n-1]
	_ = crPlane[n-1]
	nw := runtime.GOMAXPROCS(0)
	if nw <= 1 || n < 65536 {
		args := ycbcrRowArgs{cb: &cbPlane[0], y: &yPlane[0], cr: &crPlane[0], n: int64(n)}
		ycbcrToRGBSIMD(&args)
		return
	}
	if maxW := n / 32768; nw > maxW {
		nw = maxW
	}
	runWorkerSlots(nw, func(w int) {
		s := int(int64(w) * int64(n) / int64(nw))
		e := int(int64(w+1) * int64(n) / int64(nw))
		args := ycbcrRowArgs{cb: &cbPlane[s], y: &yPlane[s], cr: &crPlane[s], n: int64(e - s)}
		ycbcrToRGBSIMD(&args)
	})
}

// bt709ToLinear 将ITU-R BT.709非线性样本值转换为线性光值
// 入参: x BT.709非线性样本值
// 返回: float64 线性光样本值
func bt709ToLinear(x float64) float64 {
	if x < 0.081 {
		return x / 4.5
	}
	return math.Pow((x+0.099)/1.099, 1.0/0.45)
}

// pqToLinear 将ITU-R BT.2100 PQ非线性样本值按目标亮度转换为相对线性光值
// 入参: x PQ非线性样本值, intensityTarget 目标峰值亮度（尼特）
// 返回: float64 相对线性光样本值
func pqToLinear(x, intensityTarget float64) float64 {
	if x < 0 {
		return -pqToLinear(-x, intensityTarget)
	}
	if x == 0 || math.IsNaN(x) {
		return 0
	}
	if x >= 1.0 {
		return 10000.0 / intensityTarget
	}
	const (
		m1 = 2610.0 / 16384.0
		m2 = 2523.0 / 32.0
		c1 = 3424.0 / 4096.0
		c2 = 2413.0 / 128.0
		c3 = 2392.0 / 128.0
	)
	xp := math.Pow(x, 1.0/m2)
	num := xp - c1
	if num <= 0 {
		return 0
	}
	den := c2 - c3*xp
	if den <= 0 {
		return 10000.0 / intensityTarget
	}
	return math.Pow(num/den, 1.0/m1) * 10000.0 / intensityTarget
}

// hlgChannelToScene 将单通道HLG非线性样本值经逆OETF转换为场景线性光值
// 入参: x HLG非线性样本值
// 返回: float64 场景线性光样本值
func hlgChannelToScene(x float64) float64 {
	if x < 0 {
		return -hlgChannelToScene(-x)
	}
	if x <= 0.5 {
		return x * x / 3.0
	}
	return (math.Exp((x-hlgC)/hlgA) + hlgB) / 12.0
}

// applyTransferEOTFPlane 对单个通道平面就地应用非HLG电光传递函数或伽马解码
// 入参: plane 待就地转换的单精度平面切片, ce 源色彩编码配置, it 目标峰值亮度（尼特）
func applyTransferEOTFPlane(plane []float32, ce ColorEncoding, it float64) {
	n := len(plane)
	if n == 0 {
		return
	}
	if ce.WantICC {
		srgbToLinearSlice(plane)
		return
	}
	if ce.HaveGamma && ce.Gamma > 0 {
		invG := 1.0 / ce.Gamma
		tab := getFastLogExpTable()
		parallelRangeColor(n, 0, func(s, e int) {
			seg := plane[s:e]
			for i, v := range seg {
				fv := float64(v)
				if fv == 0 || math.IsNaN(fv) || math.IsInf(fv, 0) {
					if fv < 0 {
						seg[i] = float32(-math.Pow(-fv, invG))
					} else {
						seg[i] = float32(math.Pow(fv, invG))
					}
					continue
				}
				neg := fv < 0
				afv := fv
				if neg {
					afv = -afv
				}
				y := fastExp2F64(invG*fastLog2PosF64(afv, tab), tab)
				if res, ok := f64ExactToF32(y, 0x10000); ok {
					if neg {
						seg[i] = -res
					} else {
						seg[i] = res
					}
				} else if neg {
					seg[i] = float32(-math.Pow(afv, invG))
				} else {
					seg[i] = float32(math.Pow(afv, invG))
				}
			}
		})
		return
	}
	switch ce.TransferFunction {
	case TransferSRGB:
		srgbToLinearSlice(plane)
	case Transfer709:
		const inv045 = 1.0 / 0.45
		tab := getFastLogExpTable()
		parallelRangeColor(n, 0, func(s, e int) {
			seg := plane[s:e]
			for i, v := range seg {
				fv := float64(v)
				if fv < 0.081 {
					seg[i] = float32(fv / 4.5)
					continue
				}
				u := (fv + 0.099) / 1.099
				y := fastExp2F64(inv045*fastLog2PosF64(u, tab), tab)
				if res, ok := f64ExactToF32(y, 0x10000); ok {
					seg[i] = res
				} else {
					seg[i] = float32(bt709ToLinear(fv))
				}
			}
		})
	case TransferPQ:
		tab := getFastLogExpTable()
		parallelRangeColor(n, 0, func(s, e int) {
			seg := plane[s:e]
			for i, v := range seg {
				seg[i] = pqToLinearFastF32(v, it, tab)
			}
		})
	case TransferDCI:
		tab := getFastLogExpTable()
		parallelRangeColor(n, 0, func(s, e int) {
			seg := plane[s:e]
			for i, v := range seg {
				fv := float64(v)
				if fv == 0 || math.IsNaN(fv) || math.IsInf(fv, 0) {
					if fv < 0 {
						seg[i] = float32(-math.Pow(-fv, 2.6))
					} else {
						seg[i] = float32(math.Pow(fv, 2.6))
					}
					continue
				}
				neg := fv < 0
				afv := fv
				if neg {
					afv = -afv
				}
				y := fastExp2F64(2.6*fastLog2PosF64(afv, tab), tab)
				if res, ok := f64ExactToF32(y, 0x10000); ok {
					if neg {
						seg[i] = -res
					} else {
						seg[i] = res
					}
				} else if neg {
					seg[i] = float32(-math.Pow(afv, 2.6))
				} else {
					seg[i] = float32(math.Pow(afv, 2.6))
				}
			}
		})
	}
}

// applyTransferEOTF 按色彩编码配置对非线性RGB平面就地应用电光传递函数转换为线性光
// 入参: rPlane 红色通道平面, gPlane 绿色通道平面, bPlane 蓝色通道平面, ce 源色彩编码配置, intensityTarget 目标峰值亮度（尼特）
func applyTransferEOTF(rPlane, gPlane, bPlane []float32, ce ColorEncoding, intensityTarget float32) {
	applyTransferEOTFWorkers(rPlane, gPlane, bPlane, ce, intensityTarget, 0)
}

// applyTransferEOTFWorkers 按色彩编码配置与指定并发度对非线性RGB平面就地应用电光传递函数转换为线性光
// 入参: rPlane 红色通道平面, gPlane 绿色通道平面, bPlane 蓝色通道平面, ce 源色彩编码配置, intensityTarget 目标峰值亮度（尼特）, workers 并发工作Goroutine数量（<=0按GOMAXPROCS自动选择）
func applyTransferEOTFWorkers(rPlane, gPlane, bPlane []float32, ce ColorEncoding, intensityTarget float32, workers int) {
	if ce.ColorSpace == ColorSpaceXYB || ce.ColorSpace == ColorSpaceUnknown {
		return
	}
	if !ce.WantICC && !ce.HaveGamma && (ce.TransferFunction == TransferLinear || ce.TransferFunction == TransferUnknown) {
		return
	}
	it := float64(intensityTarget)
	if it <= 0 {
		if !ce.WantICC && !ce.HaveGamma {
			switch ce.TransferFunction {
			case TransferPQ:
				it = 10000.0
			case TransferHLG:
				it = 1000.0
			default:
				it = 255.0
			}
		} else {
			it = 255.0
		}
	}
	n := len(rPlane)
	if !ce.WantICC && !ce.HaveGamma && ce.TransferFunction == TransferHLG {
		gamma := 1.2 * math.Pow(1.111, math.Log2(it/1000.0))
		expM1 := gamma - 1.0
		tab := getFastLogExpTable()
		if gPlane != nil && bPlane != nil {
			wr, wg, wb := hlgLumaWeights(ce)
			parallelRangeColor(n, workers, func(s, e int) {
				for i := s; i < e; i++ {
					rv, gv, bv := float64(rPlane[i]), float64(gPlane[i]), float64(bPlane[i])
					r := hlgChannelToSceneFast(rv, tab)
					g := hlgChannelToSceneFast(gv, tab)
					b := hlgChannelToSceneFast(bv, tab)
					y := wr*r + wg*g + wb*b
					if y > 1e-12 {
						sc := fastExp2F64(expM1*fastLog2PosF64(y, tab), tab)
						if gamma < 1.0 && sc > 1e6 {
							sc = 1e6
						}
						rOut, rOK := f64ExactToF32(r*sc, 0x10000)
						gOut, gOK := f64ExactToF32(g*sc, 0x10000)
						bOut, bOK := f64ExactToF32(b*sc, 0x10000)
						if rOK && gOK && bOK {
							rPlane[i], gPlane[i], bPlane[i] = rOut, gOut, bOut
							continue
						}
					}
					re := hlgChannelToScene(rv)
					ge := hlgChannelToScene(gv)
					be := hlgChannelToScene(bv)
					ye := wr*re + wg*ge + wb*be
					if ye > 1e-12 {
						sc := math.Pow(ye, expM1)
						if gamma < 1.0 && sc > 1e6 {
							sc = 1e6
						}
						rPlane[i] = float32(re * sc)
						gPlane[i] = float32(ge * sc)
						bPlane[i] = float32(be * sc)
					} else {
						rPlane[i], gPlane[i], bPlane[i] = 0, 0, 0
					}
				}
			})
			return
		}
		parallelRangeColor(n, workers, func(s, e int) {
			for i := s; i < e; i++ {
				rv := float64(rPlane[i])
				v := hlgChannelToSceneFast(rv, tab)
				if v > 1e-12 {
					lv := fastExp2F64(gamma*fastLog2PosF64(v, tab), tab)
					if out, ok := f64ExactToF32(lv, 0x10000); ok {
						rPlane[i] = out
						continue
					}
				}
				ve := hlgChannelToScene(rv)
				if ve > 1e-12 {
					rPlane[i] = float32(math.Pow(ve, gamma))
				} else {
					rPlane[i] = 0
				}
			}
		})
		return
	}
	nw := normalizeWorkers(workers)
	if gPlane != nil && bPlane != nil && n >= 16384 && nw > 1 {
		if nw >= 3 {
			pls := [3][]float32{rPlane, gPlane, bPlane}
			runWorkerSlots(3, func(c int) {
				applyTransferEOTFPlane(pls[c], ce, it)
			})
			return
		}
		runWorkerSlots(2, func(slot int) {
			if slot == 0 {
				applyTransferEOTFPlane(rPlane, ce, it)
				applyTransferEOTFPlane(bPlane, ce, it)
				return
			}
			applyTransferEOTFPlane(gPlane, ce, it)
		})
		return
	}
	applyTransferEOTFPlane(rPlane, ce, it)
	applyTransferEOTFPlane(gPlane, ce, it)
	applyTransferEOTFPlane(bPlane, ce, it)
}

// rasterToXYBIntoBufs 将Raster颜色通道经线性化与色域适配直接写入调用方预分配的三通道目标缓冲
// 入参: raster 源光栅图像, ce 源色彩编码配置, iccProfile 可选内嵌ICC配置字节, oim Opsin逆矩阵与偏置参数, intensityTarget 目标峰值亮度（尼特）, workers 并发工作Goroutine数量, dst 长度为raster.Width*raster.Height的三通道目标缓冲
func rasterToXYBIntoBufs(raster *Raster, ce ColorEncoding, iccProfile []byte, oim OpsinInverseMatrix, intensityTarget float32, workers int, dst [3][]float32) {
	n := raster.Width * raster.Height
	srcPlanes := raster.floatPlanes(n)
	r, g, b := dst[0][:n], dst[1][:n], dst[2][:n]
	if ce.WantICC && len(iccProfile) > 0 {
		var mtrc *iccMatrixTRC
		if ce.RenderingIntent != IntentAbsolute && parseICCCICPOnly(iccProfile, ce.RenderingIntent) == nil {
			mtrc = parseICCMatrixTRC(iccProfile)
		}
		if mtrc != nil {
			if mtrc.isGray || raster.ColorChannels == 1 {
				src := srcPlanes[0]
				for i := range n {
					lv := float32(mtrc.trc[0].toLinear(float64(src[i])))
					r[i], g[i], b[i] = lv, lv, lv
				}
			} else {
				sr0, sg0, sb0 := srcPlanes[0], srcPlanes[1], srcPlanes[2]
				for i := range n {
					lr := mtrc.trc[0].toLinear(float64(sr0[i]))
					lg := mtrc.trc[1].toLinear(float64(sg0[i]))
					lb := mtrc.trc[2].toLinear(float64(sb0[i]))
					sr, sg, sb := mat3Vec(mtrc.iccToSRGB, lr, lg, lb)
					r[i] = float32(sr)
					g[i] = float32(sg)
					b[i] = float32(sb)
				}
			}
			linearSRGBToXYBInto(r, g, b, r, g, b, oim, intensityTarget, workers)
			return
		}
		linSRGB := defaultColorEncoding(false)
		linSRGB.TransferFunction = TransferLinear
		linSRGB.RenderingIntent = ce.RenderingIntent
		cmsIn, _ := prepareCMYKPlanesForCMS(srcPlanes, raster.ExtraChannels, raster.ColorChannels, iccProfile)
		if conv, ok := (builtinCMS{}).transformWithContext(ce, iccProfile, linSRGB, nil, cmsIn, raster.ColorChannels, intensityTarget, intensityTarget, oim); ok && len(conv) >= 3 {
			linearSRGBToXYBInto(conv[0][:n], conv[1][:n], conv[2][:n], r, g, b, oim, intensityTarget, workers)
			return
		}
	}
	if raster.ColorChannels == 1 {
		copy(r, srcPlanes[0][:n])
		copy(g, srcPlanes[0][:n])
		copy(b, srcPlanes[0][:n])
	} else {
		copy(r, srcPlanes[0][:n])
		copy(g, srcPlanes[1][:n])
		copy(b, srcPlanes[2][:n])
	}
	if !ce.WantICC && ce.ColorSpace == ColorSpaceXYB {
		unscaleXYBPlanes(r, g, b)
		return
	}
	applyTransferEOTFWorkers(r, g, b, ce, intensityTarget, workers)
	if !ce.WantICC && raster.ColorChannels >= 3 {
		if m, need := linearSRGBToTargetMatrix(ce); need {
			if invM, ok := mat3Inv(m); ok {
				applyMat3Planes(r, g, b, invM)
			}
		}
	}
	linearSRGBToXYBInto(r, g, b, r, g, b, oim, intensityTarget, workers)
}

// rasterToXYBPlanes 将Raster颜色通道经线性化与色域适配转换为XYB三通道平面
// 入参: raster 源光栅图像, ce 源色彩编码配置, iccProfile 可选内嵌ICC配置字节, oim Opsin逆矩阵与偏置参数, intensityTarget 目标峰值亮度（尼特）, workers 并发工作Goroutine数量
// 返回: []float32 X通道平面, []float32 Y通道平面, []float32 B通道平面
func rasterToXYBPlanes(raster *Raster, ce ColorEncoding, iccProfile []byte, oim OpsinInverseMatrix, intensityTarget float32, workers int) (xPlane, yPlane, bPlane []float32) {
	n := raster.Width * raster.Height
	dst := [3][]float32{make([]float32, n), make([]float32, n), make([]float32, n)}
	rasterToXYBIntoBufs(raster, ce, iccProfile, oim, intensityTarget, workers, dst)
	return dst[0], dst[1], dst[2]
}

// applyXYBToLinearTarget 将解码得到的XYB平面就地转换至目标色彩空间的线性光平面，灰度目标归并至首通道
// 入参: planes 通道平面切片, hdr 码流头配置
func applyXYBToLinearTarget(planes [][]float32, hdr *codestreamHeader) {
	ce := hdr.colorEncoding
	if !ce.WantICC && ce.ColorSpace == ColorSpaceXYB {
		scaleXYBPlanes(planes[0], planes[1], planes[2])
		return
	}
	xybToLinearSRGB(planes[0], planes[1], planes[2], hdr.opsinMatrix, hdr.toneMapping.IntensityTarget)
	if ce.ColorSpace == ColorSpaceGray {
		mergeLinearGrayPlanes(planes[0], planes[1], planes[2])
		return
	}
	if ce.WantICC {
		return
	}
	if m, need := linearSRGBToTargetMatrix(ce); need {
		applyMat3Planes(planes[0], planes[1], planes[2], m)
	}
}

// applyTargetTransferOETF 对线性光通道平面应用目标色彩编码的光电传递函数
// 入参: planes 画布通道平面切片, hdr 码流头配置
func applyTargetTransferOETF(planes [][]float32, hdr *codestreamHeader) {
	ce := hdr.colorEncoding
	if ce.WantICC || ce.ColorSpace == ColorSpaceXYB {
		return
	}
	if hdr.colorChannels() == 1 {
		applyTransferOETF(planes[0], nil, nil, ce, hdr.toneMapping.IntensityTarget)
		return
	}
	applyTransferOETF(planes[0], planes[1], planes[2], ce, hdr.toneMapping.IntensityTarget)
}

// prepareCMYKPlanesForCMS 在输入为CMYK ICC且黑色K通道不在第3索引时重排通道供CMS转换使用
// 入参: planes 输入通道平面切片, extraChannels 扩展通道元信息, numColor 主色通道数, icc 源ICC配置字节
// 返回: [][]float32 重排后的平面切片, int 原ExtraChannels中黑色通道索引（未找到时为-1）
func prepareCMYKPlanesForCMS(planes [][]float32, extraChannels []ExtraChannelInfo, numColor int, icc []byte) ([][]float32, int) {
	if len(icc) < 20 || string(icc[16:20]) != "CMYK" {
		return planes, -1
	}
	blackIdx := -1
	for e, ec := range extraChannels {
		if ec.Type == ExtraChannelBlack {
			blackIdx = e
			break
		}
	}
	if blackIdx <= 0 || numColor+blackIdx >= len(planes) {
		return planes, blackIdx
	}
	cmsPlanes := make([][]float32, len(planes))
	copy(cmsPlanes[:numColor], planes[:numColor])
	cmsPlanes[numColor] = planes[numColor+blackIdx]
	dstIdx := numColor + 1
	nExtra := min(len(extraChannels), len(planes)-numColor)
	for e := range nExtra {
		if e == blackIdx {
			continue
		}
		cmsPlanes[dstIdx] = planes[numColor+e]
		dstIdx++
	}
	if numColor+nExtra < len(planes) {
		copy(cmsPlanes[dstIdx:], planes[numColor+nExtra:])
	}
	return cmsPlanes, blackIdx
}

// applyHLGOOTFLinear 对场景线性光平面就地应用ITU-R BT.2100 HLG OOTF（正向或逆向）
// 入参: rPlane 红色或灰度线性平面, gPlane 绿色线性平面（灰度为nil）, bPlane 蓝色线性平面（灰度为nil）, ce 色彩编码, nits 目标峰值亮度（尼特）, inverse 是否执行逆OOTF
func applyHLGOOTFLinear(rPlane, gPlane, bPlane []float32, ce ColorEncoding, nits float64, inverse bool) {
	_ = applyHLGOOTFLinearCtx(context.Background(), rPlane, gPlane, bPlane, ce, nits, inverse)
}

// applyHLGOOTFLinearCtx 在Context取消控制下按4096像素分块多核并行对场景线性光平面就地应用ITU-R BT.2100 HLG OOTF
// 入参: ctx 取消控制Context, rPlane 红色或灰度线性平面, gPlane 绿色线性平面（灰度为nil）, bPlane 蓝色线性平面（灰度为nil）, ce 色彩编码, nits 目标峰值亮度（尼特）, inverse 是否执行逆OOTF
// 返回: error Context取消错误
func applyHLGOOTFLinearCtx(ctx context.Context, rPlane, gPlane, bPlane []float32, ce ColorEncoding, nits float64, inverse bool) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if nits <= 0 {
		nits = 1000.0
	}
	gamma := 1.2 * math.Pow(1.111, math.Log2(nits/1000.0))
	if inverse {
		gamma = 1.0 / gamma
	}
	n := len(rPlane)
	if n == 0 {
		return nil
	}
	const chunkSize = 4096
	if gPlane == nil || bPlane == nil {
		runGray := func(start, end int) {
			rs := rPlane[start:end]
			for i := range rs {
				v := float64(rs[i])
				if v > 1e-12 {
					rs[i] = float32(math.Pow(v, gamma))
				} else {
					rs[i] = 0
				}
			}
		}
		chunks := (n + chunkSize - 1) / chunkSize
		if chunks <= 1 || resolveWorkers(0, chunks) <= 1 {
			for start := 0; start < n; start += chunkSize {
				if err := ctx.Err(); err != nil {
					return err
				}
				runGray(start, min(start+chunkSize, n))
			}
			return nil
		}
		return runWorkers(ctx, 0, chunks, func(_ context.Context, ci int) error {
			start := ci * chunkSize
			runGray(start, min(start+chunkSize, n))
			return nil
		})
	}
	wr, wg, wb := hlgLumaWeights(ce)
	gm1 := gamma - 1.0
	clampHigh := gamma < 1.0
	runRGB := func(start, end int) {
		rs, gs, bs := rPlane[start:end], gPlane[start:end], bPlane[start:end]
		for i := range rs {
			r, g, b := float64(rs[i]), float64(gs[i]), float64(bs[i])
			y := wr*r + wg*g + wb*b
			if y > 1e-12 {
				s := math.Pow(y, gm1)
				if clampHigh && s > 1e6 {
					s = 1e6
				}
				rs[i] = float32(r * s)
				gs[i] = float32(g * s)
				bs[i] = float32(b * s)
			} else {
				rs[i], gs[i], bs[i] = 0, 0, 0
			}
		}
	}
	chunks := (n + chunkSize - 1) / chunkSize
	if chunks <= 1 || resolveWorkers(0, chunks) <= 1 {
		for start := 0; start < n; start += chunkSize {
			if err := ctx.Err(); err != nil {
				return err
			}
			runRGB(start, min(start+chunkSize, n))
		}
		return nil
	}
	return runWorkers(ctx, 0, chunks, func(_ context.Context, ci int) error {
		start := ci * chunkSize
		runRGB(start, min(start+chunkSize, n))
		return nil
	})
}

// gamutMapLinear 对线性RGB平面执行保亮度保色相色域映射，将超[0,1]范围的高光与负分量压缩至目标原色三角形内
// 入参: rPlane 红色线性平面, gPlane 绿色线性平面, bPlane 蓝色线性平面, ce 目标色彩编码
func gamutMapLinear(rPlane, gPlane, bPlane []float32, ce ColorEncoding) {
	_ = gamutMapLinearCtx(context.Background(), rPlane, gPlane, bPlane, ce)
}

// gamutMapLinearCtx 在Context取消控制下按4096像素分块多核并行执行保亮度保色相色域映射
// 入参: ctx 取消控制Context, rPlane 红色线性平面, gPlane 绿色线性平面, bPlane 蓝色线性平面, ce 目标色彩编码
// 返回: error Context取消错误
func gamutMapLinearCtx(ctx context.Context, rPlane, gPlane, bPlane []float32, ce ColorEncoding) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	n := len(rPlane)
	if n == 0 {
		return nil
	}
	wr, wg, wb := hlgLumaWeights(ce)
	runChunk := func(start, end int) {
		rs, gs, bs := rPlane[start:end], gPlane[start:end], bPlane[start:end]
		for i := range rs {
			r, g, b := float64(rs[i]), float64(gs[i]), float64(bs[i])
			l := wr*r + wg*g + wb*b
			if l <= 0 {
				rs[i], gs[i], bs[i] = 0, 0, 0
				continue
			}
			if maxC := max(r, max(g, b)); maxC > 1.0 {
				if l >= 1.0 {
					r, g, b = 1.0, 1.0, 1.0
					l = 1.0
				} else if maxC > l {
					t := (1.0 - l) / (maxC - l)
					r = l + (r-l)*t
					g = l + (g-l)*t
					b = l + (b-l)*t
				}
			}
			if minC := min(r, min(g, b)); minC < 0 && l > minC {
				t := l / (l - minC)
				r = l + (r-l)*t
				g = l + (g-l)*t
				b = l + (b-l)*t
			}
			rs[i] = float32(r)
			gs[i] = float32(g)
			bs[i] = float32(b)
		}
	}
	const chunkSize = 4096
	chunks := (n + chunkSize - 1) / chunkSize
	if chunks < 4 || resolveWorkers(0, chunks) <= 1 {
		for start := 0; start < n; start += chunkSize {
			if err := ctx.Err(); err != nil {
				return err
			}
			runChunk(start, min(start+chunkSize, n))
		}
		return nil
	}
	return runWorkers(ctx, 0, chunks, func(_ context.Context, ci int) error {
		start := ci * chunkSize
		runChunk(start, min(start+chunkSize, n))
		return nil
	})
}

// applyToneMappingLinearEx 对线性光平面执行ITU-R BT.2408标准PQ域Hermite样条色调映射与可选色域压缩
// 入参: rPlane 红色或灰度线性平面, gPlane 绿色线性平面（灰度时为nil）, bPlane 蓝色线性平面（灰度时为nil）, ce 目标色彩编码, tm 源HDR色调映射参数, srcNits 源峰值亮度（尼特）, dstNits 目标峰值亮度（尼特）, clipGamut 是否将分量压缩至目标[0,1]色域内
func applyToneMappingLinearEx(rPlane, gPlane, bPlane []float32, ce ColorEncoding, tm ToneMapping, srcNits, dstNits float64, clipGamut bool) {
	_ = applyToneMappingLinearExCtx(context.Background(), rPlane, gPlane, bPlane, ce, tm, srcNits, dstNits, clipGamut)
}

// applyToneMappingLinearExCtx 在Context取消控制下按4096像素分块多核并行执行ITU-R BT.2408标准PQ域Hermite样条色调映射与可选色域压缩
// 入参: ctx 取消控制Context, rPlane 红色或灰度线性平面, gPlane 绿色线性平面（灰度时为nil）, bPlane 蓝色线性平面（灰度时为nil）, ce 目标色彩编码, tm 源HDR色调映射参数, srcNits 源峰值亮度（尼特）, dstNits 目标峰值亮度（尼特）, clipGamut 是否将分量压缩至目标[0,1]色域内
// 返回: error Context取消错误
func applyToneMappingLinearExCtx(ctx context.Context, rPlane, gPlane, bPlane []float32, ce ColorEncoding, tm ToneMapping, srcNits, dstNits float64, clipGamut bool) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if dstNits <= 0 || srcNits <= dstNits {
		return nil
	}
	n := len(rPlane)
	if n == 0 {
		return nil
	}
	minSrcNits := 0.0
	if tm.MinNits > 0 {
		minSrcNits = min(float64(tm.MinNits), dstNits*0.99)
	}
	pqMasterMin := linearToPQ(minSrcNits/10000.0, 10000.0)
	pqMasterMax := linearToPQ(srcNits/10000.0, 10000.0)
	pqTargetMax := linearToPQ(dstNits/10000.0, 10000.0)
	invSpan := 1.0 / max(1e-9, pqMasterMax-pqMasterMin)
	maxLum := (pqTargetMax - pqMasterMin) * invSpan
	ksMax := clamp01(1.5*maxLum - 0.5)
	ks := ksMax
	if tm.LinearBelow > 0 {
		kneeNits := float64(tm.LinearBelow)
		if tm.RelativeToMax {
			kneeNits *= dstNits
		}
		if kneeNits > minSrcNits && kneeNits < dstNits {
			pqKnee := (linearToPQ(kneeNits/10000.0, 10000.0) - pqMasterMin) * invSpan
			if pqKnee > ks && pqKnee < maxLum {
				ks = pqKnee
			}
		}
	}
	bMin := -pqMasterMin * invSpan
	span := max(1e-9, pqMasterMax-pqMasterMin)
	invOneMinusKS := 1.0 / max(1e-9, 1.0-ks)
	alpha := (1.0 - ks) / max(1e-9, maxLum-ks)
	alphaMinus1 := alpha - 1.0
	maxLumMinusKS := maxLum - ks
	invMaxLum := 1.0 / max(1e-9, maxLum)
	outNitsScale := 10000.0 / dstNits
	useHyperbolic := maxLum < 1.0/3.0 || ks > ksMax
	mapLuma := func(lRel float64) float64 {
		lNits := lRel * srcNits
		if lNits <= minSrcNits {
			return 0
		}
		a := (linearToPQ(lNits/10000.0, 10000.0) - pqMasterMin) * invSpan
		b := a
		if a > ks {
			if a >= 1.0 {
				b = maxLum
			} else if useHyperbolic {
				t := (a - ks) * invOneMinusKS
				b = ks + maxLumMinusKS*(alpha*t/(1.0+alphaMinus1*t))
			} else {
				t := (a - ks) * invOneMinusKS
				t2 := t * t
				t3 := t2 * t
				b = (2.0*t3-3.0*t2+1.0)*ks + (t3-2.0*t2+t)*(1.0-ks) + (-2.0*t3+3.0*t2)*maxLum
			}
		}
		e3 := b
		if pqMasterMin > 0 {
			u := max(0.0, 1.0-b*invMaxLum)
			u2 := u * u
			e3 = b + bMin*u2*u2
		}
		outPQ := e3*span + pqMasterMin
		if outPQ <= 0 {
			return 0
		}
		return pqToLinear(outPQ, 10000.0) * outNitsScale
	}
	const chunkSize = 4096
	if gPlane == nil || bPlane == nil {
		runGray := func(start, end int) {
			rs := rPlane[start:end]
			for i := range rs {
				l := float64(rs[i])
				if l > 0 {
					l = mapLuma(l)
				}
				rs[i] = float32(l)
			}
		}
		chunks := (n + chunkSize - 1) / chunkSize
		if chunks <= 1 || resolveWorkers(0, chunks) <= 1 {
			for start := 0; start < n; start += chunkSize {
				if err := ctx.Err(); err != nil {
					return err
				}
				runGray(start, min(start+chunkSize, n))
			}
			return nil
		}
		return runWorkers(ctx, 0, chunks, func(_ context.Context, ci int) error {
			start := ci * chunkSize
			runGray(start, min(start+chunkSize, n))
			return nil
		})
	}
	wr, wg, wb := hlgLumaWeights(ce)
	runRGB := func(start, end int) {
		rs, gs, bs := rPlane[start:end], gPlane[start:end], bPlane[start:end]
		for i := range rs {
			r := float64(rs[i])
			g := float64(gs[i])
			b := float64(bs[i])
			l := wr*r + wg*g + wb*b
			if l > 1e-12 {
				lOut := mapLuma(l)
				s := lOut / l
				r *= s
				g *= s
				b *= s
				if clipGamut {
					maxC := max(r, max(g, b))
					if maxC > 1.0 {
						if lOut >= 1.0 {
							r, g, b = 1.0, 1.0, 1.0
							lOut = 1.0
						} else if maxC > lOut {
							t := (1.0 - lOut) / (maxC - lOut)
							r = lOut + (r-lOut)*t
							g = lOut + (g-lOut)*t
							b = lOut + (b-lOut)*t
						}
					}
					minC := min(r, min(g, b))
					if minC < 0 && lOut > minC {
						t := lOut / (lOut - minC)
						r = lOut + (r-lOut)*t
						g = lOut + (g-lOut)*t
						b = lOut + (b-lOut)*t
					}
				}
			} else {
				r, g, b = 0, 0, 0
			}
			rs[i] = float32(r)
			gs[i] = float32(g)
			bs[i] = float32(b)
		}
	}
	chunks := (n + chunkSize - 1) / chunkSize
	if chunks <= 1 || resolveWorkers(0, chunks) <= 1 {
		for start := 0; start < n; start += chunkSize {
			if err := ctx.Err(); err != nil {
				return err
			}
			runRGB(start, min(start+chunkSize, n))
		}
		return nil
	}
	return runWorkers(ctx, 0, chunks, func(_ context.Context, ci int) error {
		start := ci * chunkSize
		runRGB(start, min(start+chunkSize, n))
		return nil
	})
}

// iccOutputColorSpace 返回ICC配置文件的输出设备色彩空间签名（DeviceLink取头偏移20至24，其余取16至20）
// 入参: icc ICC配置文件字节切片
// 返回: string 4字节色彩空间签名，配置过短时返回空字符串
func iccOutputColorSpace(icc []byte) string {
	if len(icc) >= 24 && string(icc[12:16]) == "link" {
		return string(icc[20:24])
	}
	if len(icc) >= 20 {
		return string(icc[16:20])
	}
	return ""
}

// isHDRTransfer 判断目标色彩编码是否采用PQ或HLG高动态范围传递函数
// 入参: ce 色彩编码配置
// 返回: bool 是否为HDR传递函数
func isHDRTransfer(ce ColorEncoding) bool {
	return !ce.WantICC && !ce.HaveGamma && (ce.TransferFunction == TransferPQ || ce.TransferFunction == TransferHLG)
}

// convertOutputColorSpace 将解码后的通道平面转换到目标色彩空间并按需执行HDR色调映射与外部CMS变换
// 入参: ctx 用于取消控制的上下文, planes 画布通道平面切片, srcLinear 输入主色平面是否已处于线性光空间, hdr 码流头配置, dstCE 目标色彩编码（nil保持源编码）, dstICC 目标ICC配置（非空时优先生效）, displayNits 目标显示峰值亮度（尼特，非正数自动推导）, cms 可选外部色彩管理系统, numColor 源主色通道数
// 返回: [][]float32 转换后的通道平面切片, ColorEncoding 输出色彩编码, []byte 输出ICC配置, int 输出主色通道数, bool 是否由外部CMS完成色彩转换, error 取消或外部CMS转换错误
func convertOutputColorSpace(
	ctx context.Context,
	planes [][]float32,
	srcLinear bool,
	hdr *codestreamHeader,
	dstCE *ColorEncoding,
	dstICC []byte,
	displayNits float32,
	cms ColorManagementSystem,
	numColor int,
) ([][]float32, ColorEncoding, []byte, int, bool, error) {
	return convertOutputColorSpaceWithLimits(ctx, planes, srcLinear, hdr, dstCE, dstICC, displayNits, cms, numColor, Limits{})
}

// convertOutputColorSpaceWithLimits 在资源限制与上下文控制下将解码后的通道平面转换到目标色彩空间
// 入参: ctx 用于取消控制的上下文, planes 画布通道平面切片, srcLinear 输入主色平面是否已处于线性光空间, hdr 码流头配置, dstCE 目标色彩编码（nil保持源编码）, dstICC 目标ICC配置（非空时优先生效）, displayNits 目标显示峰值亮度（尼特，非正数自动推导）, cms 可选外部色彩管理系统, numColor 源主色通道数, limits 资源上限配置
// 返回: [][]float32 转换后的通道平面切片, ColorEncoding 输出色彩编码, []byte 输出ICC配置, int 输出主色通道数, bool 是否由外部CMS完成色彩转换, error 取消、超限或外部CMS转换错误
func convertOutputColorSpaceWithLimits(
	ctx context.Context,
	planes [][]float32,
	srcLinear bool,
	hdr *codestreamHeader,
	dstCE *ColorEncoding,
	dstICC []byte,
	displayNits float32,
	cms ColorManagementSystem,
	numColor int,
	limits Limits,
) ([][]float32, ColorEncoding, []byte, int, bool, error) {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return nil, ColorEncoding{}, nil, 0, false, err
	}
	srcCE := hdr.colorEncoding
	srcICC := hdr.iccProfile
	targetCE := srcCE
	outICC := append([]byte(nil), srcICC...)
	if len(dstICC) > 0 {
		targetCE = defaultColorEncoding(false)
		if iccOutputColorSpace(dstICC) == "GRAY" {
			targetCE = defaultColorEncoding(true)
		}
		if dstCE != nil {
			targetCE.RenderingIntent = dstCE.RenderingIntent
		}
		targetCE.WantICC = true
		outICC = append([]byte(nil), dstICC...)
	} else if dstCE != nil {
		targetCE = *dstCE
		targetCE.WantICC = false
		outICC = nil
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
	var srcMTRC *iccMatrixTRC
	var srcProf *iccProfileParsed
	if !srcLinear && srcCE.WantICC && len(srcICC) > 0 {
		if parseICCCICPOnly(srcICC, srcCE.RenderingIntent) == nil {
			srcMTRC = parseICCMatrixTRC(srcICC)
		}
		if srcMTRC == nil {
			var err error
			srcProf, err = parseICCProfileWithOptions(ctx, srcICC, limits, iccLoadA2B)
			if err != nil {
				return nil, ColorEncoding{}, nil, 0, false, err
			}
		}
	}
	var dstMTRC *iccMatrixTRC
	var dstProf *iccProfileParsed
	if len(outICC) > 0 {
		if dstCE == nil && len(outICC) >= 68 {
			targetCE.RenderingIntent = RenderingIntent(binary.BigEndian.Uint32(outICC[64:68]) & 3)
		}
		if parseICCCICPOnly(outICC, targetCE.RenderingIntent) == nil {
			dstMTRC = parseICCMatrixTRC(outICC)
		}
		if dstMTRC == nil {
			var err error
			dstProf, err = parseICCProfileWithOptions(ctx, outICC, limits, iccDestLoadMask(outICC))
			if err != nil {
				return nil, ColorEncoding{}, nil, 0, false, err
			}
		}
	}
	srcEffCE := srcCE
	if srcProf != nil && srcProf.hasCICP && (isHDRTransfer(srcProf.cicpCE) || (srcProf.mtrc == nil && pickICCLUT(srcProf.a2b, srcProf.intent) == nil)) {
		srcEffCE = srcProf.cicpCE
	}
	dstEffCE := targetCE
	if dstProf != nil && dstProf.hasCICP && (isHDRTransfer(dstProf.cicpCE) || (dstProf.mtrc == nil && pickICCLUT(dstProf.b2a, dstProf.intent) == nil)) {
		dstEffCE = dstProf.cicpCE
	}
	srcIsPQ := !srcEffCE.WantICC && !srcEffCE.HaveGamma && srcEffCE.TransferFunction == TransferPQ
	srcIsHLG := !srcEffCE.WantICC && !srcEffCE.HaveGamma && srcEffCE.TransferFunction == TransferHLG
	dstIsHLG := dstEffCE.ColorSpace != ColorSpaceXYB && !dstEffCE.WantICC && !dstEffCE.HaveGamma && dstEffCE.TransferFunction == TransferHLG
	dstIsPQ := dstEffCE.ColorSpace != ColorSpaceXYB && !dstEffCE.WantICC && !dstEffCE.HaveGamma && dstEffCE.TransferFunction == TransferPQ
	cmsSrcCE := srcCE
	cmsSrcICC := srcICC
	if srcLinear {
		if srcCE.WantICC {
			cmsSrcCE = defaultColorEncoding(numColor == 1)
			cmsSrcCE.TransferFunction = TransferLinear
			cmsSrcICC = nil
		} else {
			cmsSrcCE.HaveGamma = false
			cmsSrcCE.TransferFunction = TransferLinear
		}
	}
	srcNits := float64(hdr.toneMapping.IntensityTarget)
	if srcNits <= 0 {
		if srcIsPQ {
			srcNits = 10000.0
		} else if srcIsHLG {
			srcNits = 1000.0
		} else {
			srcNits = 255.0
		}
	}
	outNits := float64(displayNits)
	keepSrcICC := dstCE == nil && len(dstICC) == 0 && srcCE.WantICC
	if outNits <= 0 {
		if keepSrcICC || targetCE.ColorSpace == ColorSpaceXYB {
			outNits = srcNits
		} else if !isHDRTransfer(dstEffCE) && (isHDRTransfer(srcEffCE) || srcNits > 255.0) {
			outNits = 255.0
		} else if !isHDRTransfer(srcEffCE) && dstIsHLG && srcNits <= 255.0 {
			outNits = 1000.0
		} else if !isHDRTransfer(srcEffCE) && dstIsPQ && srcNits <= 255.0 {
			outNits = 10000.0
		} else {
			outNits = srcNits
		}
	}
	needToneMap := false
	if targetCE.ColorSpace == ColorSpaceXYB {
		needToneMap = displayNits > 0 && srcNits > outNits
	} else {
		needToneMap = (srcNits > outNits && !srcIsHLG) || (outNits > srcNits && (dstIsPQ || dstIsHLG)) || (!isHDRTransfer(dstEffCE) && (srcIsPQ || srcIsHLG)) || (srcIsHLG && dstIsHLG && srcNits != outNits)
	}
	effCMS := cms
	if effCMS == nil && (dstCE != nil || len(dstICC) > 0 || (srcLinear && srcCE.WantICC) || needToneMap) {
		srcNeedCLUT := !srcLinear && srcCE.WantICC && len(srcICC) > 0 && srcMTRC == nil
		dstNeedCLUT := len(outICC) > 0 && dstMTRC == nil
		needAbsCMS := targetCE.RenderingIntent == IntentAbsolute && (len(outICC) > 0 || (!srcLinear && len(srcICC) > 0))
		if srcNeedCLUT || dstNeedCLUT || needAbsCMS {
			effCMS = builtinCMS{limits: limits}
		}
	}
	callCMS := func(sCE ColorEncoding, sICC []byte, sProf *iccProfileParsed, dCE ColorEncoding, dICC []byte, dProf *iccProfileParsed, ps [][]float32, nc int, sNits, dNits float32) ([][]float32, bool, error) {
		if bc, ok := effCMS.(builtinCMS); ok {
			effLim := bc.limits
			if effLim == (Limits{}) {
				effLim = limits
			}
			if len(sICC) > 0 && sProf == nil {
				var err error
				sProf, err = parseICCProfileWithOptions(ctx, sICC, effLim, iccLoadA2B)
				if err != nil {
					return nil, false, err
				}
				if sProf == nil {
					return nil, false, nil
				}
			}
			if len(dICC) > 0 && dProf == nil {
				var err error
				dProf, err = parseICCProfileWithOptions(ctx, dICC, effLim, iccDestLoadMask(dICC))
				if err != nil {
					return nil, false, err
				}
				if dProf == nil {
					return nil, false, nil
				}
			}
			return bc.transformWithProfilesCtx(ctx, sCE, sProf, dCE, dProf, ps, nc, sNits, dNits, hdr.opsinMatrix)
		}
		out, err := effCMS.Transform(ctx, CMSTransformRequest{
			SrcColorEncoding:   sCE,
			SrcICC:             sICC,
			DstColorEncoding:   dCE,
			DstICC:             dICC,
			Planes:             ps,
			NumColor:           nc,
			SrcNits:            sNits,
			DstNits:            dNits,
			OpsinInverseMatrix: hdr.opsinMatrix,
		})
		if err != nil {
			return nil, false, err
		}
		return out, len(out) > 0, nil
	}
	dstIsCMYK := iccOutputColorSpace(outICC) == "CMYK"
	cmsInputICC := cmsSrcICC
	if len(cmsInputICC) == 0 && len(outICC) >= 24 && string(outICC[12:16]) == "link" {
		cmsInputICC = outICC
	}
	cmsPlanes, blackIdx := prepareCMYKPlanesForCMS(planes, hdr.extraChannels, numColor, cmsInputICC)
	if effCMS != nil && !needToneMap && (dstCE != nil || len(dstICC) > 0 || (srcLinear && srcCE.WantICC)) {
		var cmsSrcProf *iccProfileParsed
		if len(cmsSrcICC) > 0 {
			cmsSrcProf = srcProf
		}
		converted, ok, err := callCMS(cmsSrcCE, cmsSrcICC, cmsSrcProf, targetCE, outICC, dstProf, cmsPlanes, numColor, float32(srcNits), float32(outNits))
		if err != nil {
			return nil, ColorEncoding{}, nil, 0, false, err
		}
		if ok {
			outC := 3
			if targetCE.ColorSpace == ColorSpaceGray {
				outC = 1
			}
			if blackIdx > 0 && len(converted) == outC+len(hdr.extraChannels) {
				restored := make([][]float32, len(converted))
				copy(restored[:outC], converted[:outC])
				restored[outC+blackIdx] = converted[outC]
				srcIdx := outC + 1
				for e := range len(hdr.extraChannels) {
					if e == blackIdx {
						continue
					}
					restored[outC+e] = converted[srcIdx]
					srcIdx++
				}
				converted = restored
			} else if dstIsCMYK && blackIdx > 0 && len(converted) == 4+len(hdr.extraChannels) {
				restored := make([][]float32, 3+len(hdr.extraChannels))
				copy(restored[:3], converted[:3])
				restored[3+blackIdx] = converted[3]
				srcIdx := 5
				for e := range len(hdr.extraChannels) {
					if e == blackIdx {
						continue
					}
					restored[3+e] = converted[srcIdx]
					srcIdx++
				}
				converted = restored
			}
			return converted, targetCE, outICC, outC, true, nil
		}
	}
	n := len(planes[0])
	r := make([]float32, n)
	g := make([]float32, n)
	b := make([]float32, n)
	if numColor == 1 {
		copy(r, planes[0])
		copy(g, planes[0])
		copy(b, planes[0])
	} else {
		copy(r, planes[0])
		copy(g, planes[1])
		copy(b, planes[2])
	}
	if srcCE.ColorSpace == ColorSpaceXYB {
		if targetCE.ColorSpace == ColorSpaceXYB && !needToneMap {
			numExtra := len(planes) - numColor
			outPlanes := make([][]float32, 3+numExtra)
			outPlanes[0], outPlanes[1], outPlanes[2] = r, g, b
			copy(outPlanes[3:], planes[numColor:])
			return outPlanes, targetCE, nil, 3, false, nil
		}
		unscaleXYBPlanes(r, g, b)
		xybToLinearSRGB(r, g, b, hdr.opsinMatrix, float32(srcNits))
		srcLinear = true
		srcCE = defaultColorEncoding(false)
	}
	cmsUsed := false
	srcHLGScene := false
	srcWideGamutICC := false
	if !srcLinear {
		if srcCE.WantICC {
			if srcMTRC != nil {
				if srcMTRC.isGray || numColor == 1 {
					for i := range n {
						lv := float32(srcMTRC.trc[0].toLinear(float64(r[i])))
						r[i], g[i], b[i] = lv, lv, lv
					}
				} else {
					for i := range n {
						lr := srcMTRC.trc[0].toLinear(float64(r[i]))
						lg := srcMTRC.trc[1].toLinear(float64(g[i]))
						lb := srcMTRC.trc[2].toLinear(float64(b[i]))
						sr, sg, sb := mat3Vec(srcMTRC.iccToSRGB, lr, lg, lb)
						r[i], g[i], b[i] = float32(sr), float32(sg), float32(sb)
					}
					id := mat3{1, 0, 0, 0, 1, 0, 0, 0, 1}
					for k := range 9 {
						if math.Abs(srcMTRC.iccToSRGB[k]-id[k]) > 1e-3 {
							srcWideGamutICC = true
							break
						}
					}
				}
				srcCE.WantICC = false
				srcCE.Primaries = PrimariesSRGB
				srcCE.WhitePoint = WhitePointD65
			} else if effCMS != nil {
				linSRGB := defaultColorEncoding(false)
				linSRGB.TransferFunction = TransferLinear
				linSRGB.RenderingIntent = targetCE.RenderingIntent
				converted, ok, err := callCMS(srcCE, srcICC, srcProf, linSRGB, nil, nil, cmsPlanes, numColor, float32(srcNits), float32(srcNits))
				if err != nil {
					return nil, ColorEncoding{}, nil, 0, false, err
				}
				if ok && len(converted) >= 3 {
					copy(r, converted[0])
					copy(g, converted[1])
					copy(b, converted[2])
					srcCE = linSRGB
					cmsUsed = true
					if srcProf != nil && srcProf.hasCICP && srcProf.cicpCE.Primaries != PrimariesSRGB {
						srcWideGamutICC = true
					}
				} else {
					applyTransferEOTF(r, g, b, srcCE, float32(srcNits))
				}
			} else {
				applyTransferEOTF(r, g, b, srcCE, float32(srcNits))
			}
		} else if srcIsHLG && (dstIsHLG || !isHDRTransfer(dstEffCE)) {
			for i := range n {
				r[i] = float32(hlgChannelToScene(float64(r[i])))
				g[i] = float32(hlgChannelToScene(float64(g[i])))
				b[i] = float32(hlgChannelToScene(float64(b[i])))
			}
			srcHLGScene = true
		} else {
			applyTransferEOTF(r, g, b, srcCE, float32(srcNits))
		}
	} else if srcCE.WantICC {
		srcCE.WantICC = false
		srcCE.Primaries = PrimariesSRGB
		srcCE.WhitePoint = WhitePointD65
	} else if srcIsHLG && (dstIsHLG || !isHDRTransfer(dstEffCE)) {
		if err := applyHLGOOTFLinearCtx(ctx, r, g, b, srcCE, srcNits, true); err != nil {
			return nil, ColorEncoding{}, nil, 0, false, err
		}
		srcHLGScene = true
	}
	srcHLGApplied := false
	if srcHLGScene && !dstIsHLG {
		if err := applyHLGOOTFLinearCtx(ctx, r, g, b, srcCE, outNits, false); err != nil {
			return nil, ColorEncoding{}, nil, 0, false, err
		}
		srcHLGScene = false
		srcHLGApplied = true
	}
	if !srcCE.WantICC && (numColor == 3 || (numColor == 1 && targetCE.RenderingIntent == IntentAbsolute && srcCE.WhitePoint != 0 && srcCE.WhitePoint != WhitePointD65)) {
		srcForMat := srcCE
		srcForMat.RenderingIntent = targetCE.RenderingIntent
		if numColor == 1 {
			srcForMat.ColorSpace = ColorSpaceRGB
			srcForMat.Primaries = PrimariesSRGB
		}
		if m, need := linearSRGBToTargetMatrix(srcForMat); need {
			if invM, ok := mat3Inv(m); ok {
				applyMat3Planes(r[:n], g[:n], b[:n], invM)
			}
		}
	}
	tmSrcNits := srcNits
	if srcIsPQ && !isHDRTransfer(dstEffCE) && tmSrcNits <= outNits {
		maxLin := 1.0
		for i := range n {
			if v := float64(r[i]); v > maxLin {
				maxLin = v
			}
			if v := float64(g[i]); v > maxLin {
				maxLin = v
			}
			if v := float64(b[i]); v > maxLin {
				maxLin = v
			}
		}
		if maxLin > 1.0 {
			peakNits := min(10000.0, tmSrcNits*maxLin)
			if peakNits > outNits {
				sc := float32(tmSrcNits / peakNits)
				for i := range n {
					r[i] *= sc
					g[i] *= sc
					b[i] *= sc
				}
				tmSrcNits = peakNits
			}
		}
	}
	if targetCE.ColorSpace == ColorSpaceXYB {
		if !srcHLGApplied && displayNits > 0 && tmSrcNits > outNits {
			if err := applyToneMappingLinearExCtx(ctx, r, g, b, defaultColorEncoding(false), hdr.toneMapping, tmSrcNits, outNits, false); err != nil {
				return nil, ColorEncoding{}, nil, 0, false, err
			}
		}
		xp, yp, bp := linearSRGBToXYB(r, g, b, hdr.opsinMatrix, float32(outNits))
		scaleXYBPlanes(xp, yp, bp)
		numExtra := len(planes) - numColor
		outPlanes := make([][]float32, 3+numExtra)
		outPlanes[0], outPlanes[1], outPlanes[2] = xp, yp, bp
		copy(outPlanes[3:], planes[numColor:])
		return outPlanes, targetCE, nil, 3, cmsUsed, nil
	}
	if effCMS != nil && (len(outICC) > 0 || (dstCE != nil && !srcHLGScene)) {
		tr := append([]float32(nil), r...)
		tg := append([]float32(nil), g...)
		tb := append([]float32(nil), b...)
		if !srcHLGApplied && tmSrcNits > outNits {
			if err := applyToneMappingLinearExCtx(ctx, tr, tg, tb, defaultColorEncoding(false), hdr.toneMapping, tmSrcNits, outNits, false); err != nil {
				return nil, ColorEncoding{}, nil, 0, false, err
			}
		} else if !srcHLGApplied && outNits > tmSrcNits && (dstIsPQ || dstIsHLG) {
			sc := float32(tmSrcNits / outNits)
			for i := range n {
				tr[i] *= sc
				tg[i] *= sc
				tb[i] *= sc
			}
		}
		linSRGB := defaultColorEncoding(false)
		linSRGB.TransferFunction = TransferLinear
		linSRGB.RenderingIntent = targetCE.RenderingIntent
		numExtra := len(planes) - numColor
		tmpPlanes := make([][]float32, 3+numExtra)
		tmpPlanes[0], tmpPlanes[1], tmpPlanes[2] = tr, tg, tb
		copy(tmpPlanes[3:], planes[numColor:])
		converted, ok, err := callCMS(linSRGB, nil, nil, targetCE, outICC, dstProf, tmpPlanes, 3, float32(outNits), float32(outNits))
		if err != nil {
			return nil, ColorEncoding{}, nil, 0, false, err
		}
		if ok {
			outC := 3
			if targetCE.ColorSpace == ColorSpaceGray {
				outC = 1
			}
			return converted, targetCE, outICC, outC, true, nil
		}
	}
	outNumColor := 3
	var gOut, bOut []float32
	if !targetCE.WantICC {
		dstMTRC = nil
	}
	tmCE := defaultColorEncoding(false)
	needGamutMap := false
	if targetCE.ColorSpace == ColorSpaceGray {
		outNumColor = 1
		mergeLinearGrayPlanes(r[:n], g[:n], b[:n])
	} else {
		gOut, bOut = g, b
		if targetCE.WantICC {
			if dstMTRC != nil && !dstMTRC.isGray {
				if invM, ok := mat3Inv(dstMTRC.iccToSRGB); ok {
					applyMat3Planes(r[:n], g[:n], b[:n], invM)
				}
			}
		} else {
			tmCE = targetCE
			if m, need := linearSRGBToTargetMatrix(targetCE); need {
				applyMat3Planes(r[:n], g[:n], b[:n], m)
			}
			if (srcWideGamutICC && targetCE.Primaries == PrimariesSRGB) || (!srcCE.WantICC && srcCE.Primaries != targetCE.Primaries && (targetCE.Primaries == PrimariesSRGB || (srcCE.Primaries == PrimariesBT2100 && targetCE.Primaries == PrimariesP3))) {
				needGamutMap = true
			}
		}
	}
	if srcHLGScene {
		for i := range n {
			r[i] = float32(linearToHLGChannel(float64(r[i])))
			if gOut != nil {
				gOut[i] = float32(linearToHLGChannel(float64(gOut[i])))
				bOut[i] = float32(linearToHLGChannel(float64(bOut[i])))
			}
		}
		numExtra := len(planes) - numColor
		outPlanes := make([][]float32, outNumColor+numExtra)
		if outNumColor == 1 {
			outPlanes[0] = r
		} else {
			outPlanes[0], outPlanes[1], outPlanes[2] = r, g, b
		}
		copy(outPlanes[outNumColor:], planes[numColor:])
		return outPlanes, targetCE, outICC, outNumColor, cmsUsed, nil
	} else if srcHLGApplied {
		if gOut != nil {
			if err := gamutMapLinearCtx(ctx, r, gOut, bOut, tmCE); err != nil {
				return nil, ColorEncoding{}, nil, 0, false, err
			}
		} else {
			for i := range n {
				r[i] = float32(clamp01(float64(r[i])))
			}
		}
	} else if tmSrcNits > outNits {
		if err := applyToneMappingLinearExCtx(ctx, r, gOut, bOut, tmCE, hdr.toneMapping, tmSrcNits, outNits, true); err != nil {
			return nil, ColorEncoding{}, nil, 0, false, err
		}
	} else if outNits > tmSrcNits && (dstIsPQ || dstIsHLG) {
		sc := float32(tmSrcNits / outNits)
		for i := range n {
			r[i] *= sc
			if gOut != nil {
				gOut[i] *= sc
				bOut[i] *= sc
			}
		}
	} else if needGamutMap && gOut != nil && !isHDRTransfer(targetCE) {
		if err := gamutMapLinearCtx(ctx, r, gOut, bOut, tmCE); err != nil {
			return nil, ColorEncoding{}, nil, 0, false, err
		}
	}
	if targetCE.WantICC {
		if dstMTRC != nil {
			if outNumColor == 1 || dstMTRC.isGray {
				for i := range n {
					r[i] = float32(dstMTRC.trc[0].fromLinear(float64(r[i])))
				}
			} else {
				for i := range n {
					r[i] = float32(dstMTRC.trc[0].fromLinear(float64(r[i])))
					g[i] = float32(dstMTRC.trc[1].fromLinear(float64(g[i])))
					b[i] = float32(dstMTRC.trc[2].fromLinear(float64(b[i])))
				}
			}
		} else {
			applyTransferOETF(r, gOut, bOut, defaultColorEncoding(outNumColor == 1), float32(outNits))
		}
	} else {
		applyTransferOETF(r, gOut, bOut, targetCE, float32(outNits))
	}
	numExtra := len(planes) - numColor
	outPlanes := make([][]float32, outNumColor+numExtra)
	if outNumColor == 1 {
		outPlanes[0] = r
	} else {
		outPlanes[0], outPlanes[1], outPlanes[2] = r, g, b
	}
	copy(outPlanes[outNumColor:], planes[numColor:])
	return outPlanes, targetCE, outICC, outNumColor, cmsUsed, nil
}

// invertOrientationRect 将应用EXIF方向后的输出矩形区域逆映射回未旋转原始编码画布坐标系
// 入参: rect 输出坐标系中的矩形区域, rawW 原始编码画布宽度, rawH 原始编码画布高度, ori 图像方向枚举
// 返回: image.Rectangle 原始编码画布坐标系中的对应矩形区域
func invertOrientationRect(rect image.Rectangle, rawW, rawH int, ori Orientation) image.Rectangle {
	switch ori {
	case OrientationFlipHorizontal:
		return image.Rect(rawW-rect.Max.X, rect.Min.Y, rawW-rect.Min.X, rect.Max.Y)
	case OrientationRotate180:
		return image.Rect(rawW-rect.Max.X, rawH-rect.Max.Y, rawW-rect.Min.X, rawH-rect.Min.Y)
	case OrientationFlipVertical:
		return image.Rect(rect.Min.X, rawH-rect.Max.Y, rect.Max.X, rawH-rect.Min.Y)
	case OrientationTranspose:
		return image.Rect(rect.Min.Y, rect.Min.X, rect.Max.Y, rect.Max.X)
	case OrientationRotate90CW:
		return image.Rect(rect.Min.Y, rawH-rect.Max.X, rect.Max.Y, rawH-rect.Min.X)
	case OrientationAntiTranspose:
		return image.Rect(rawW-rect.Max.Y, rawH-rect.Max.X, rawW-rect.Min.Y, rawH-rect.Min.X)
	case OrientationRotate90CCW:
		return image.Rect(rawW-rect.Max.Y, rect.Min.X, rawW-rect.Min.Y, rect.Max.X)
	default:
		return rect
	}
}

// applyOrientationStrip 对指定源行范围执行外提方向分支与32x32缓存分块翻转或旋转变换
// 入参: src 源通道平面, dst 目标通道平面, w 源平面宽度, h 源平面高度, dstW 目标宽度, y0 起始行, y1 结束行（不含）, ori 目标方向枚举
func applyOrientationStrip[T any](src, dst []T, w, h, dstW, y0, y1 int, ori Orientation) {
	switch ori {
	case OrientationFlipHorizontal:
		for y := y0; y < y1; y++ {
			sRow := src[y*w : (y+1)*w]
			dRow := dst[y*w : (y+1)*w]
			for x := range w {
				dRow[w-1-x] = sRow[x]
			}
		}
	case OrientationRotate180:
		for y := y0; y < y1; y++ {
			sRow := src[y*w : (y+1)*w]
			dRow := dst[(h-1-y)*w : (h-y)*w]
			for x := range w {
				dRow[w-1-x] = sRow[x]
			}
		}
	case OrientationFlipVertical:
		for y := y0; y < y1; y++ {
			copy(dst[(h-1-y)*w:(h-y)*w], src[y*w:(y+1)*w])
		}
	case OrientationTranspose:
		const tile = 32
		for by := y0; by < y1; by += tile {
			ey := min(by+tile, y1)
			for bx := 0; bx < w; bx += tile {
				ex := min(bx+tile, w)
				for y := by; y < ey; y++ {
					sRow := src[y*w:]
					for x := bx; x < ex; x++ {
						dst[x*dstW+y] = sRow[x]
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
					sRow := src[y*w:]
					dx := h - 1 - y
					for x := bx; x < ex; x++ {
						dst[x*dstW+dx] = sRow[x]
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
					sRow := src[y*w:]
					dx := h - 1 - y
					for x := bx; x < ex; x++ {
						dst[(w-1-x)*dstW+dx] = sRow[x]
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
					sRow := src[y*w:]
					for x := bx; x < ex; x++ {
						dst[(w-1-x)*dstW+y] = sRow[x]
					}
				}
			}
		}
	}
}

// applyOrientationPlane 按EXIF方向对通道平面执行分块多核翻转或旋转变换
// 入参: src 源通道平面, w 源平面宽度, h 源平面高度, ori 目标方向枚举
// 返回: []T 变换后的通道平面, int 变换后宽度, int 变换后高度
func applyOrientationPlane[T any](src []T, w, h int, ori Orientation) ([]T, int, int) {
	if ori <= OrientationIdentity || ori > OrientationRotate90CCW || w <= 0 || h <= 0 || len(src) < w*h {
		return src, w, h
	}
	dstW, dstH := w, h
	if ori >= OrientationTranspose {
		dstW, dstH = h, w
	}
	dst := make([]T, dstW*dstH)
	n := w * h
	nw := runtime.GOMAXPROCS(0)
	if nw <= 1 || n < 65536 || h < 64 {
		applyOrientationStrip(src, dst, w, h, dstW, 0, h, ori)
		return dst, dstW, dstH
	}
	if maxW := h / 32; nw > maxW {
		nw = maxW
	}
	runWorkerSlots(nw, func(i int) {
		y0 := i * h / nw
		y1 := (i + 1) * h / nw
		applyOrientationStrip(src, dst, w, h, dstW, y0, y1, ori)
	})
	return dst, dstW, dstH
}

// applyOrientationPlanePooled 按EXIF方向将浮点平面分块多核变换至分桶对象池缓冲以消除临时旋转堆分配
// 入参: src 源浮点通道平面, w 源平面宽度, h 源平面高度, ori 目标方向枚举
// 返回: []float32 变换后的浮点平面, int 变换后宽度, int 变换后高度, *float32Buf 对应的池化缓冲句柄（未旋转时为nil）
func applyOrientationPlanePooled(src []float32, w, h int, ori Orientation) ([]float32, int, int, *float32Buf) {
	if ori <= OrientationIdentity || ori > OrientationRotate90CCW || w <= 0 || h <= 0 || len(src) < w*h {
		return src, w, h, nil
	}
	dstW, dstH := w, h
	if ori >= OrientationTranspose {
		dstW, dstH = h, w
	}
	buf := getFilterBuf(dstW * dstH)
	dst := buf.data
	n := w * h
	nw := runtime.GOMAXPROCS(0)
	if nw <= 1 || n < 65536 || h < 64 {
		applyOrientationStrip(src, dst, w, h, dstW, 0, h, ori)
		return dst, dstW, dstH, buf
	}
	if maxW := h / 32; nw > maxW {
		nw = maxW
	}
	runWorkerSlots(nw, func(i int) {
		y0 := i * h / nw
		y1 := (i + 1) * h / nw
		applyOrientationStrip(src, dst, w, h, dstW, y0, y1, ori)
	})
	return dst, dstW, dstH, buf
}

// toLinear 按ICC曲线执行电光转换将非线性样本映射为线性光值
// 入参: x 非线性输入样本值
// 返回: float64 线性光样本值
func (c *iccCurve) toLinear(x float64) float64 {
	switch c.kind {
	case 0:
		return x
	case 1:
		if x < 0 {
			return -math.Pow(-x, c.gamma)
		}
		return math.Pow(x, c.gamma)
	case 2:
		n := len(c.lut)
		if !(x > 0) {
			return c.lut[0]
		}
		if x >= 1 {
			return c.lut[n-1]
		}
		pos := x * float64(n-1)
		idx := min(int(pos), n-2)
		frac := pos - float64(idx)
		return c.lut[idx]*(1.0-frac) + c.lut[idx+1]*frac
	case 3:
		g, a, b, cc, d, e, f := c.params[0], c.params[1], c.params[2], c.params[3], c.params[4], c.params[5], c.params[6]
		switch c.funcType {
		case 0:
			if x < 0 {
				return -math.Pow(-x, g)
			}
			return math.Pow(x, g)
		case 1:
			v := a*x + b
			if v <= 0 {
				return 0
			}
			return math.Pow(v, g)
		case 2:
			v := a*x + b
			if v <= 0 {
				return cc
			}
			return math.Pow(v, g) + cc
		case 3:
			if x < 0 && (d > 0 || (d == 0 && b == 0)) {
				return -c.toLinear(-x)
			}
			if x < d {
				return cc * x
			}
			v := a*x + b
			if v <= 0 {
				return 0
			}
			return math.Pow(v, g)
		case 4:
			if x < d {
				return cc*x + f
			}
			v := a*x + b
			if v <= 0 {
				return e
			}
			return math.Pow(v, g) + e
		}
	}
	return x
}

// fromLinear 按ICC曲线执行逆电光转换将线性光值映射为非线性编码值
// 入参: y 线性光样本值
// 返回: float64 非线性编码样本值
func (c *iccCurve) fromLinear(y float64) float64 {
	switch c.kind {
	case 0:
		return y
	case 1:
		invG := 1.0 / c.gamma
		if y < 0 {
			return -math.Pow(-y, invG)
		}
		return math.Pow(y, invG)
	case 2:
		n := len(c.lut)
		if c.lut[0] > c.lut[n-1] {
			if y >= c.lut[0] {
				return 0
			}
			if y <= c.lut[n-1] {
				return 1
			}
			lo, hi := 0, n-1
			for lo+1 < hi {
				mid := (lo + hi) >> 1
				if c.lut[mid] >= y {
					lo = mid
				} else {
					hi = mid
				}
			}
			span := c.lut[lo] - c.lut[hi]
			frac := 0.0
			if span > 1e-12 {
				frac = (c.lut[lo] - y) / span
			}
			return (float64(lo) + frac) / float64(n-1)
		}
		if y <= c.lut[0] {
			return 0
		}
		if y >= c.lut[n-1] {
			return 1
		}
		lo, hi := 0, n-1
		for lo+1 < hi {
			mid := (lo + hi) >> 1
			if c.lut[mid] <= y {
				lo = mid
			} else {
				hi = mid
			}
		}
		span := c.lut[hi] - c.lut[lo]
		frac := 0.0
		if span > 1e-12 {
			frac = (y - c.lut[lo]) / span
		}
		return (float64(lo) + frac) / float64(n-1)
	case 3:
		g, a, b, cc, d, e, f := c.params[0], c.params[1], c.params[2], c.params[3], c.params[4], c.params[5], c.params[6]
		invG := 1.0 / g
		switch c.funcType {
		case 0:
			if y < 0 {
				return -math.Pow(-y, invG)
			}
			return math.Pow(y, invG)
		case 1:
			if a == 0 {
				return 0
			}
			if y <= 0 {
				return max(0.0, -b/a)
			}
			return max(0.0, (math.Pow(y, invG)-b)/a)
		case 2:
			if a == 0 {
				return 0
			}
			if y <= cc {
				return max(0.0, -b/a)
			}
			return max(0.0, (math.Pow(y-cc, invG)-b)/a)
		case 3:
			if y < 0 && ((d > 0 && cc > 0) || (d == 0 && b == 0)) {
				return -c.fromLinear(-y)
			}
			yd := cc * d
			if (cc > 0 && y < yd) || (cc < 0 && y > yd) {
				return y / cc
			}
			if cc == 0 && y <= 0 {
				return max(0.0, d)
			}
			if a == 0 {
				return d
			}
			if y <= 0 {
				return max(d, -b/a)
			}
			x := (math.Pow(y, invG) - b) / a
			if a > 0 && x < d {
				return d
			}
			return x
		case 4:
			yd := cc*d + f
			asc := cc > 0 || (cc == 0 && a >= 0)
			if (asc && y < yd) || (!asc && y > yd) {
				if math.Abs(cc) > 1e-12 {
					return (y - f) / cc
				}
				return d
			}
			if a == 0 {
				return d
			}
			v := y - e
			if v <= 0 {
				if a > 0 {
					return max(d, -b/a)
				}
				return d
			}
			x := (math.Pow(v, invG) - b) / a
			if a > 0 && x < d {
				return d
			}
			return x
		}
	}
	return y
}
