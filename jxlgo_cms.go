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
	"errors"
	"image"
	"math"
	"math/bits"
	"sync/atomic"
)

// iccPCSXYZ与iccPCSLab定义ICC配置文件连接空间类型
const (
	iccPCSXYZ = uint8(0)
	iccPCSLab = uint8(1)
)

// iccLUTMft1至iccLUTMBA定义ICC查找表标签解析类型，iccLoadA2B至iccLoadBoth控制按需加载方向掩码
const (
	iccLUTMft1  = uint8(1)
	iccLUTMft2  = uint8(2)
	iccLUTMAB   = uint8(3)
	iccLUTMBA   = uint8(4)
	iccLoadA2B  = uint8(1)
	iccLoadB2A  = uint8(2)
	iccLoadBoth = iccLoadA2B | iccLoadB2A
)

// iccD50WhiteXYZ与errCMSChunkUnsupported定义ICC标准D50白点与CMS分块哨兵错误
var (
	iccD50WhiteXYZ         = [3]float64{0.96420288, 1.0, 0.82490540}
	errCMSChunkUnsupported = errors.New("cms chunk unsupported")
)

// builtinCMS 实现支持ICC v2/v4四面体CLUT、Matrix-TRC与可选黑点补偿的内置色彩管理系统
type builtinCMS struct {
	bpc bool
}

// iccLUTPipeline 表示解析后的单个ICC A2B或B2A多维查找表变换管线
type iccLUTPipeline struct {
	kind      uint8
	inCh      int
	outCh     int
	pcs       uint8
	hasMat    bool
	mat       mat3
	matOff    [3]float64
	inCurves  []iccCurve
	mCurves   []iccCurve
	outCurves []iccCurve
	grid      [4]int
	clutData  []float64
}

// iccProfileParsed 表示解析后的完整ICC配置文件（支持Matrix-TRC、CLUT、CICP、DeviceLink、白点、黑点与色度适配）
type iccProfileParsed struct {
	version      uint8
	profileClass string
	colorSpace   string
	dstSpace     string
	isDeviceLink bool
	hasCICP      bool
	cicpCE       ColorEncoding
	intent       RenderingIntent
	hasWtpt      bool
	wtpt         [3]float64
	hasBkpt      bool
	bkpt         [3]float64
	hasChad      bool
	chad         mat3
	mtrc         *iccMatrixTRC
	rgbToXYZD50  mat3
	xyzD50ToRGB  mat3
	hasXYZToRGB  bool
	a2b          [3]*iccLUTPipeline
	b2a          [3]*iccLUTPipeline
}

// displayBandSource 封装单个输入通道的浮点或整数平面视图，供64行分块行带直出零整图拷贝读取
type displayBandSource struct {
	fp []float32
	ip []int32
	bd BitDepth
}

// NewBuiltinCMS 创建内置纯Go ICC v2/v4色彩管理系统，支持Matrix-TRC、mft1/mft2与mAB/mBA四面体CLUT及CMYK/Lab转换
// 返回: ColorManagementSystem 内置色彩管理系统实例
func NewBuiltinCMS() ColorManagementSystem {
	return builtinCMS{}
}

// NewBuiltinCMSWithBPC 创建启用Adobe黑点补偿（BPC）的内置纯Go ICC v2/v4色彩管理系统
// 返回: ColorManagementSystem 启用黑点补偿的内置色彩管理系统实例
func NewBuiltinCMSWithBPC() ColorManagementSystem {
	return builtinCMS{bpc: true}
}

// parseICCCICPOnly 轻量提取ICC配置中的cicp标签色彩编码而不展开任何CLUT表
// 入参: raw 原始ICC配置文件字节切片, intent 渲染意图
// 返回: *ColorEncoding 存在合法RGB cicp标签时返回对应编码，否则返回nil
func parseICCCICPOnly(raw []byte, intent RenderingIntent) *ColorEncoding {
	if len(raw) < 132 || string(raw[36:40]) != "acsp" || string(raw[16:20]) != "RGB " {
		return nil
	}
	tagCountU := uint64(binary.BigEndian.Uint32(raw[128:132]))
	if tagCountU == 0 || tagCountU > (uint64(len(raw))-132)/12 {
		return nil
	}
	tagCount := int(tagCountU)
	rawLen := uint64(len(raw))
	for i := range tagCount {
		base := 132 + i*12
		if string(raw[base:base+4]) != "cicp" {
			continue
		}
		off := uint64(binary.BigEndian.Uint32(raw[base+4 : base+8]))
		sz := uint64(binary.BigEndian.Uint32(raw[base+8 : base+12]))
		if off < 128 || sz < 12 || off > rawLen || sz > rawLen-off {
			return nil
		}
		cicp := raw[int(off):int(off+sz)]
		if string(cicp[:4]) == "cicp" && cicp[10] == 0 && cicp[11] == 1 {
			if ce, ok := parseCICPColorEncoding(cicp[8], cicp[9], intent); ok {
				return &ce
			}
		}
		return nil
	}
	return nil
}

// iccDestLoadMask 返回目标ICC配置文件所需的CLUT方向加载掩码
// 入参: raw 原始ICC配置文件字节切片
// 返回: uint8 DeviceLink返回iccLoadA2B，其余返回iccLoadB2A
func iccDestLoadMask(raw []byte) uint8 {
	if len(raw) >= 16 && string(raw[12:16]) == "link" {
		return iccLoadA2B
	}
	return iccLoadB2A
}

// parseFullICCProfile 解析完整ICC v2/v4配置文件中的版本、色空签名、白点、黑点、色度适配、Matrix-TRC及全部A2B/B2A CLUT标签
// 入参: raw 原始ICC配置文件字节切片
// 返回: *iccProfileParsed 解析后的ICC配置对象，格式非法或缺少有效变换时返回nil
func parseFullICCProfile(raw []byte) *iccProfileParsed {
	prof, err := parseICCProfileWithOptions(context.Background(), raw, iccLoadBoth)
	if err != nil {
		return nil
	}
	return prof
}

// parseICCProfileWithOptions 在上下文取消控制下按需解析ICC v2/v4配置文件
// 入参: ctx 用于取消控制的上下文, raw 原始ICC配置文件字节切片, loadMask 需加载的A2B或B2A方向掩码
// 返回: *iccProfileParsed 解析后的ICC配置对象, error 上下文取消时返回错误，格式非法返回nil和nil
func parseICCProfileWithOptions(ctx context.Context, raw []byte, loadMask uint8) (*iccProfileParsed, error) {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(raw) < 132 || string(raw[36:40]) != "acsp" {
		return nil, nil
	}
	profileClass := string(raw[12:16])
	cs := string(raw[16:20])
	pcsStr := string(raw[20:24])
	isLink := profileClass == "link"
	var pcs uint8
	if !isLink {
		switch pcsStr {
		case "XYZ ":
			pcs = iccPCSXYZ
		case "Lab ":
			pcs = iccPCSLab
		default:
			return nil, nil
		}
	}
	tagCountU := uint64(binary.BigEndian.Uint32(raw[128:132]))
	if tagCountU == 0 || tagCountU > (uint64(len(raw))-132)/12 {
		return nil, nil
	}
	tagCount := int(tagCountU)
	prof := &iccProfileParsed{
		version:      raw[8],
		profileClass: profileClass,
		colorSpace:   cs,
		dstSpace:     pcsStr,
		isDeviceLink: isLink,
		intent:       RenderingIntent(binary.BigEndian.Uint32(raw[64:68]) & 3),
	}
	type tagSpan struct {
		off uint64
		sz  uint64
	}
	tags := make(map[string][]byte, tagCount)
	tagSpans := make(map[string]tagSpan, tagCount)
	rawLen := uint64(len(raw))
	for i := range tagCount {
		base := 132 + i*12
		sig := string(raw[base : base+4])
		off := uint64(binary.BigEndian.Uint32(raw[base+4 : base+8]))
		sz := uint64(binary.BigEndian.Uint32(raw[base+8 : base+12]))
		if off < 128 || sz == 0 || off > rawLen || sz > rawLen-off {
			continue
		}
		if _, exists := tags[sig]; !exists {
			tags[sig] = raw[int(off):int(off+sz)]
			tagSpans[sig] = tagSpan{off: off, sz: sz}
		}
	}
	if cs == "RGB " {
		if cicp, ok := tags["cicp"]; ok && len(cicp) >= 12 && string(cicp[:4]) == "cicp" && cicp[10] == 0 && cicp[11] == 1 {
			if ce, ok := parseCICPColorEncoding(cicp[8], cicp[9], prof.intent); ok {
				prof.hasCICP = true
				prof.cicpCE = ce
			}
		}
	}
	if wt, ok := tags["wtpt"]; ok && len(wt) >= 20 && string(wt[:4]) == "XYZ " {
		prof.hasWtpt = true
		prof.wtpt = [3]float64{
			s15Fixed16(wt[8:12]),
			s15Fixed16(wt[12:16]),
			s15Fixed16(wt[16:20]),
		}
	}
	if bk, ok := tags["bkpt"]; ok && len(bk) >= 20 && string(bk[:4]) == "XYZ " {
		prof.hasBkpt = true
		prof.bkpt = [3]float64{
			s15Fixed16(bk[8:12]),
			s15Fixed16(bk[12:16]),
			s15Fixed16(bk[16:20]),
		}
	}
	if ch, ok := tags["chad"]; ok && len(ch) >= 44 && string(ch[:4]) == "sf32" {
		prof.hasChad = true
		for i := range 9 {
			prof.chad[i] = s15Fixed16(ch[8+i*4 : 12+i*4])
		}
	}
	type lutKey struct {
		off    uint64
		sz     uint64
		isAToB bool
	}
	lutCache := make(map[lutKey]*iccLUTPipeline, 6)
	loadLUT := func(sig string, isAToB bool) (*iccLUTPipeline, error) {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		d, ok := tags[sig]
		if !ok {
			return nil, nil
		}
		sp := tagSpans[sig]
		key := lutKey{off: sp.off, sz: sp.sz, isAToB: isAToB}
		if cached, hit := lutCache[key]; hit {
			return cached, nil
		}
		p, err := parseICCLUTTag(ctx, d, pcs, cs, isAToB)
		if err != nil {
			return nil, err
		}
		lutCache[key] = p
		return p, nil
	}
	if isLink {
		loadMask &= iccLoadA2B
	}
	a2bNames := [3]string{"A2B0", "A2B1", "A2B2"}
	b2aNames := [3]string{"B2A0", "B2A1", "B2A2"}
	hasLUT := false
	if loadMask&iccLoadA2B != 0 {
		for i := range 3 {
			p, err := loadLUT(a2bNames[i], true)
			if err != nil {
				return nil, err
			}
			if p != nil {
				prof.a2b[i] = p
				hasLUT = true
			}
		}
	}
	if loadMask&iccLoadB2A != 0 {
		for i := range 3 {
			p, err := loadLUT(b2aNames[i], false)
			if err != nil {
				return nil, err
			}
			if p != nil {
				prof.b2a[i] = p
				hasLUT = true
			}
		}
	}
	prof.mtrc, prof.rgbToXYZD50 = parseICCMatrixTRCBasic(tags, cs, pcs)
	if prof.mtrc != nil && !prof.mtrc.isGray {
		prof.xyzD50ToRGB, prof.hasXYZToRGB = mat3Inv(prof.rgbToXYZD50)
	}
	if !hasLUT && prof.mtrc == nil && !prof.hasCICP {
		return nil, nil
	}
	return prof, nil
}

// parseICCMatrixTRCBasic 从已索引的ICC标签表解析RGB或灰度Matrix-TRC模型及原始D50转换矩阵
// 入参: tags ICC标签签名与载荷映射表, cs 设备色彩空间签名, pcs 连接空间编码
// 返回: *iccMatrixTRC 解析后的Matrix-TRC模型, mat3 原始RGB到XYZ D50矩阵
func parseICCMatrixTRCBasic(tags map[string][]byte, cs string, pcs uint8) (*iccMatrixTRC, mat3) {
	if cs == "GRAY" {
		kTRC, ok := tags["kTRC"]
		if !ok {
			return nil, mat3{}
		}
		c, ok := parseICCCurveTag(kTRC)
		if !ok {
			return nil, mat3{}
		}
		return &iccMatrixTRC{
			isGray: true,
			trc:    [3]iccCurve{c, c, c},
		}, mat3{}
	}
	if cs != "RGB " || pcs != iccPCSXYZ {
		return nil, mat3{}
	}
	rXYZ, ok1 := tags["rXYZ"]
	gXYZ, ok2 := tags["gXYZ"]
	bXYZ, ok3 := tags["bXYZ"]
	rTRC, ok4 := tags["rTRC"]
	gTRC, ok5 := tags["gTRC"]
	bTRC, ok6 := tags["bTRC"]
	if !ok1 || !ok2 || !ok3 || !ok4 || !ok5 || !ok6 {
		return nil, mat3{}
	}
	if len(rXYZ) < 20 || len(gXYZ) < 20 || len(bXYZ) < 20 {
		return nil, mat3{}
	}
	if string(rXYZ[:4]) != "XYZ " || string(gXYZ[:4]) != "XYZ " || string(bXYZ[:4]) != "XYZ " {
		return nil, mat3{}
	}
	c0, ok1 := parseICCCurveTag(rTRC)
	c1, ok2 := parseICCCurveTag(gTRC)
	c2, ok3 := parseICCCurveTag(bTRC)
	if !ok1 || !ok2 || !ok3 {
		return nil, mat3{}
	}
	rgbToXYZD50 := mat3{
		s15Fixed16(rXYZ[8:12]), s15Fixed16(gXYZ[8:12]), s15Fixed16(bXYZ[8:12]),
		s15Fixed16(rXYZ[12:16]), s15Fixed16(gXYZ[12:16]), s15Fixed16(bXYZ[12:16]),
		s15Fixed16(rXYZ[16:20]), s15Fixed16(gXYZ[16:20]), s15Fixed16(bXYZ[16:20]),
	}
	return &iccMatrixTRC{
		iccToSRGB: mat3Mul(xyzD50ToSRGBMat, rgbToXYZD50),
		trc:       [3]iccCurve{c0, c1, c2},
	}, rgbToXYZD50
}

// parseICCLUTTag 解析ICC mft1、mft2、mAB或mBA查找表标签构造通用CLUT管线
// 入参: ctx 用于取消控制的上下文, data 标签完整字节载荷, pcs 连接空间编码, inputSpace 设备色彩空间签名, isAToB 是否为设备到PCS方向
// 返回: *iccLUTPipeline 解析后的查找表管线, error 上下文取消时返回错误
func parseICCLUTTag(ctx context.Context, data []byte, pcs uint8, inputSpace string, isAToB bool) (*iccLUTPipeline, error) {
	if len(data) < 32 {
		return nil, nil
	}
	sig := string(data[:4])
	switch sig {
	case "mft1":
		return parseICCMft(ctx, data, false, pcs, inputSpace, isAToB)
	case "mft2":
		return parseICCMft(ctx, data, true, pcs, inputSpace, isAToB)
	case "mAB ":
		return parseICCMAB(ctx, data, true, pcs)
	case "mBA ":
		return parseICCMAB(ctx, data, false, pcs)
	default:
		return nil, nil
	}
}

// parseICCMft 解析ICC v2 mft1（8位）或mft2（16位）查找表标签
// 入参: ctx 用于取消控制的上下文, data 标签完整字节载荷, is16 是否为16位mft2格式, pcs 连接空间编码, inputSpace 设备色彩空间签名, isAToB 是否为A2B方向
// 返回: *iccLUTPipeline 解析后的查找表管线, error 上下文取消时返回错误
func parseICCMft(ctx context.Context, data []byte, is16 bool, pcs uint8, inputSpace string, isAToB bool) (*iccLUTPipeline, error) {
	if len(data) < 52 {
		return nil, nil
	}
	inCh := int(data[8])
	outCh := int(data[9])
	gridPts := int(data[10])
	if inCh < 1 || inCh > 4 || outCh < 1 || outCh > 4 || gridPts < 2 {
		return nil, nil
	}
	var mat mat3
	for i := range 9 {
		mat[i] = s15Fixed16(data[12+i*4 : 16+i*4])
	}
	off := 48
	inEnt := 256
	outEnt := 256
	if is16 {
		inEnt = int(binary.BigEndian.Uint16(data[48:50]))
		outEnt = int(binary.BigEndian.Uint16(data[50:52]))
		if inEnt < 2 || outEnt < 2 {
			return nil, nil
		}
		off = 52
	}
	maxIntU := uint64(int(^uint(0) >> 1))
	clutNodes := uint64(1)
	for range inCh {
		hi, prod := bits.Mul64(clutNodes, uint64(gridPts))
		if hi != 0 || prod > maxIntU {
			return nil, nil
		}
		clutNodes = prod
	}
	hiS, clutSamples := bits.Mul64(clutNodes, uint64(outCh))
	if hiS != 0 || clutSamples >= maxIntU {
		return nil, nil
	}
	elemBytes := uint64(1)
	if is16 {
		elemBytes = 2
	}
	hiC, clutBytes := bits.Mul64(clutSamples, elemBytes)
	curveBytes := uint64(inCh*inEnt+outCh*outEnt) * elemBytes
	if hiC != 0 || clutBytes > uint64(len(data)) || curveBytes > uint64(len(data))-clutBytes || uint64(off) > uint64(len(data))-clutBytes-curveBytes {
		return nil, nil
	}
	inCurves := make([]iccCurve, inCh)
	for c := range inCh {
		lut := make([]float64, inEnt)
		for i := range inEnt {
			if is16 {
				lut[i] = float64(binary.BigEndian.Uint16(data[off:off+2])) / 65535.0
				off += 2
			} else {
				lut[i] = float64(data[off]) / 255.0
				off++
			}
		}
		inCurves[c] = iccCurve{kind: 2, lut: lut}
	}
	clut := make([]float64, clutSamples, clutSamples+1)
	for i := range clut {
		if i&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
		}
		if is16 {
			clut[i] = float64(binary.BigEndian.Uint16(data[off:off+2])) / 65535.0
			off += 2
		} else {
			clut[i] = float64(data[off]) / 255.0
			off++
		}
	}
	outCurves := make([]iccCurve, outCh)
	for c := range outCh {
		lut := make([]float64, outEnt)
		for i := range outEnt {
			if is16 {
				lut[i] = float64(binary.BigEndian.Uint16(data[off:off+2])) / 65535.0
				off += 2
			} else {
				lut[i] = float64(data[off]) / 255.0
				off++
			}
		}
		outCurves[c] = iccCurve{kind: 2, lut: lut}
	}
	kind := iccLUTMft1
	if is16 {
		kind = iccLUTMft2
	}
	var grid [4]int
	for d := range inCh {
		grid[d] = gridPts
	}
	hasMat := (!isAToB && pcs == iccPCSXYZ && inCh == 3) || (isAToB && inputSpace == "XYZ " && inCh == 3)
	return &iccLUTPipeline{
		kind:      kind,
		inCh:      inCh,
		outCh:     outCh,
		pcs:       pcs,
		hasMat:    hasMat,
		mat:       mat,
		inCurves:  inCurves,
		outCurves: outCurves,
		grid:      grid,
		clutData:  clut,
	}, nil
}

// parseICCMAB 解析ICC v4 lutAToBType（mAB）或lutBToAType（mBA）查找表标签
// 入参: ctx 用于取消控制的上下文, data 标签完整字节载荷, isAToB 为真时按mAB解析否则按mBA解析, pcs 连接空间编码
// 返回: *iccLUTPipeline 解析后的查找表管线, error 上下文取消时返回错误
func parseICCMAB(ctx context.Context, data []byte, isAToB bool, pcs uint8) (*iccLUTPipeline, error) {
	inCh := int(data[8])
	outCh := int(data[9])
	if inCh < 1 || inCh > 4 || outCh < 1 || outCh > 4 {
		return nil, nil
	}
	dataLen := uint64(len(data))
	offB := uint64(binary.BigEndian.Uint32(data[12:16]))
	offMat := uint64(binary.BigEndian.Uint32(data[16:20]))
	offM := uint64(binary.BigEndian.Uint32(data[20:24]))
	offCLUT := uint64(binary.BigEndian.Uint32(data[24:28]))
	offA := uint64(binary.BigEndian.Uint32(data[28:32]))
	if offB == 0 || (inCh != outCh && offCLUT == 0) || (offA != 0 && offCLUT == 0) {
		return nil, nil
	}
	if (offM != 0) != (offMat != 0) {
		return nil, nil
	}
	if offMat != 0 && ((isAToB && outCh != 3) || (!isAToB && inCh != 3)) {
		return nil, nil
	}
	var grid [4]int
	var clutSamples uint64
	var clutPrec int
	if offCLUT != 0 {
		if offCLUT < 32 || offCLUT > dataLen || dataLen-offCLUT < 20 {
			return nil, nil
		}
		oc := int(offCLUT)
		clutPrec = int(data[oc+16])
		if clutPrec != 1 && clutPrec != 2 {
			return nil, nil
		}
		maxIntU := uint64(int(^uint(0) >> 1))
		nodes := uint64(1)
		for d := range inCh {
			g := int(data[oc+d])
			if g < 2 {
				return nil, nil
			}
			grid[d] = g
			hi, prod := bits.Mul64(nodes, uint64(g))
			if hi != 0 || prod > maxIntU {
				return nil, nil
			}
			nodes = prod
		}
		hiS, cs := bits.Mul64(nodes, uint64(outCh))
		if hiS != 0 || cs >= maxIntU {
			return nil, nil
		}
		clutSamples = cs
		hiB, needBytes := bits.Mul64(clutSamples, uint64(clutPrec))
		if hiB != 0 || dataLen-(offCLUT+20) < needBytes {
			return nil, nil
		}
	}
	if offMat != 0 && (offMat < 32 || offMat > dataLen || dataLen-offMat < 48) {
		return nil, nil
	}
	parseCurves := func(off uint64, count int) ([]iccCurve, bool, error) {
		if off == 0 {
			return nil, true, nil
		}
		if off < 32 || off >= dataLen {
			return nil, false, nil
		}
		cs := make([]iccCurve, count)
		pos := off
		for i := range count {
			if err := ctx.Err(); err != nil {
				return nil, false, err
			}
			if pos > dataLen || dataLen-pos < 12 {
				return nil, false, nil
			}
			c, step, ok := parseICCCurveSubtag(data[int(pos):])
			if !ok {
				return nil, false, nil
			}
			cs[i] = c
			pos += (uint64(step) + 3) &^ 3
		}
		return cs, true, nil
	}
	bCount := outCh
	aCount := inCh
	if !isAToB {
		bCount = inCh
		aCount = outCh
	}
	bCurves, ok, err := parseCurves(offB, bCount)
	if err != nil || !ok {
		return nil, err
	}
	aCurves, ok, err := parseCurves(offA, aCount)
	if err != nil || !ok {
		return nil, err
	}
	mCurves, ok, err := parseCurves(offM, bCount)
	if err != nil || !ok {
		return nil, err
	}
	var hasMat bool
	var mat mat3
	var matOff [3]float64
	if offMat != 0 {
		hasMat = true
		om := int(offMat)
		for i := range 9 {
			mat[i] = s15Fixed16(data[om+i*4 : om+4+i*4])
		}
		for i := range 3 {
			matOff[i] = s15Fixed16(data[om+36+i*4 : om+40+i*4])
		}
	}
	var clut []float64
	if offCLUT != 0 {
		clut = make([]float64, clutSamples, clutSamples+1)
		pos := int(offCLUT) + 20
		for i := range clut {
			if i&4095 == 0 {
				if err := ctx.Err(); err != nil {
					return nil, err
				}
			}
			if clutPrec == 2 {
				clut[i] = float64(binary.BigEndian.Uint16(data[pos:pos+2])) / 65535.0
				pos += 2
			} else {
				clut[i] = float64(data[pos]) / 255.0
				pos++
			}
		}
	}
	kind := iccLUTMAB
	inCurves := aCurves
	outCurves := bCurves
	if !isAToB {
		kind = iccLUTMBA
		inCurves = bCurves
		outCurves = aCurves
	}
	return &iccLUTPipeline{
		kind:      kind,
		inCh:      inCh,
		outCh:     outCh,
		pcs:       pcs,
		hasMat:    hasMat,
		mat:       mat,
		matOff:    matOff,
		inCurves:  inCurves,
		mCurves:   mCurves,
		outCurves: outCurves,
		grid:      grid,
		clutData:  clut,
	}, nil
}

// parseICCCurveSubtag 解析ICC mAB或mBA内嵌的curv或para曲线子标签并返回实际占用字节数
// 入参: data 从曲线子标签起始位置开始的字节切片
// 返回: iccCurve 解析后的曲线结构, int 子标签占用字节长度, bool 标签是否合法可解析
func parseICCCurveSubtag(data []byte) (iccCurve, int, bool) {
	c, ok := parseICCCurveTag(data)
	if !ok {
		return iccCurve{}, 0, false
	}
	switch string(data[:4]) {
	case "curv":
		cnt := int(binary.BigEndian.Uint32(data[8:12]))
		return c, 12 + cnt*2, true
	default:
		paramCounts := [5]int{1, 3, 4, 5, 7}
		return c, 12 + paramCounts[c.funcType]*4, true
	}
}

// applyICCCurveToLinearF64 原地批量对双精度切片应用ICC电光曲线变换
// 入参: c ICC曲线指针, vals 待原地变换双精度切片, clampIn 是否在求值前钳位输入至单位区间
func applyICCCurveToLinearF64(c *iccCurve, vals []float64, clampIn bool) {
	n := len(vals)
	if n == 0 {
		return
	}
	_ = vals[n-1]
	switch c.kind {
	case 0:
		if clampIn {
			for i := range n {
				vals[i] = clamp01(vals[i])
			}
		}
	case 2:
		lut := c.lut
		ln := len(lut)
		if ln == 2 && lut[0] == 0 && lut[1] == 1 {
			for i := range n {
				vals[i] = clamp01(vals[i])
			}
			return
		}
		scale := float64(ln - 1)
		maxIdx := ln - 2
		loVal, hiVal := lut[0], lut[ln-1]
		for i := range n {
			x := vals[i]
			if !(x > 0) {
				vals[i] = loVal
				continue
			}
			if x >= 1 {
				vals[i] = hiVal
				continue
			}
			pos := x * scale
			idx := min(int(pos), maxIdx)
			frac := pos - float64(idx)
			vals[i] = lut[idx]*(1.0-frac) + lut[idx+1]*frac
		}
	default:
		if clampIn {
			for i := range n {
				vals[i] = c.toLinear(clamp01(vals[i]))
			}
			return
		}
		for i := range n {
			vals[i] = c.toLinear(vals[i])
		}
	}
}

// isSRGBParametricCurve 判断ICC参数曲线是否与标准sRGB传递函数等价（误差在1e-4以内）
// 入参: c ICC曲线指针
// 返回: bool 是否匹配标准sRGB传递函数
func isSRGBParametricCurve(c *iccCurve) bool {
	if c == nil || c.kind != 3 || c.funcType != 3 {
		return false
	}
	return math.Abs(c.params[0]-2.4) < 1e-4 &&
		math.Abs(c.params[1]-1.0/1.055) < 1e-4 &&
		math.Abs(c.params[2]-0.055/1.055) < 1e-4 &&
		math.Abs(c.params[3]-1.0/12.92) < 1e-4 &&
		math.Abs(c.params[4]-0.04045) < 1e-4
}

// applyICCCurveToLinearF32ToF64 批量将单精度输入切片经ICC电光曲线写入双精度输出切片
// 入参: c ICC曲线指针, src 单精度源切片, dst 双精度目标切片
func applyICCCurveToLinearF32ToF64(c *iccCurve, src []float32, dst []float64) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = src[n-1]
	_ = dst[n-1]
	switch c.kind {
	case 0:
		for i := range n {
			dst[i] = float64(src[i])
		}
	case 1:
		g := c.gamma
		tab := getFastLogExpTable()
		for i := range n {
			x := float64(src[i])
			if x > 0 {
				dst[i] = fastExp2F64(g*fastLog2PosF64(x, tab), tab)
			} else if x < 0 {
				dst[i] = -fastExp2F64(g*fastLog2PosF64(-x, tab), tab)
			} else {
				dst[i] = 0
			}
		}
	case 2:
		lut := c.lut
		ln := len(lut)
		scale := float64(ln - 1)
		maxIdx := ln - 2
		loVal, hiVal := lut[0], lut[ln-1]
		for i := range n {
			x := float64(src[i])
			if !(x > 0) {
				dst[i] = loVal
				continue
			}
			if x >= 1 {
				dst[i] = hiVal
				continue
			}
			pos := x * scale
			idx := min(int(pos), maxIdx)
			frac := pos - float64(idx)
			dst[i] = lut[idx]*(1.0-frac) + lut[idx+1]*frac
		}
	case 3:
		g, a, b, cc, d, e, f := c.params[0], c.params[1], c.params[2], c.params[3], c.params[4], c.params[5], c.params[6]
		tab := getFastLogExpTable()
		switch c.funcType {
		case 0:
			for i := range n {
				x := float64(src[i])
				if x > 0 {
					dst[i] = fastExp2F64(g*fastLog2PosF64(x, tab), tab)
				} else if x < 0 {
					dst[i] = -fastExp2F64(g*fastLog2PosF64(-x, tab), tab)
				} else {
					dst[i] = 0
				}
			}
		case 1:
			for i := range n {
				v := a*float64(src[i]) + b
				if v > 0 {
					dst[i] = fastExp2F64(g*fastLog2PosF64(v, tab), tab)
				} else {
					dst[i] = 0
				}
			}
		case 2:
			for i := range n {
				v := a*float64(src[i]) + b
				if v > 0 {
					dst[i] = fastExp2F64(g*fastLog2PosF64(v, tab), tab) + cc
				} else {
					dst[i] = cc
				}
			}
		case 3:
			for i := range n {
				x := float64(src[i])
				if x >= d {
					v := a*x + b
					if v > 0 {
						dst[i] = fastExp2F64(g*fastLog2PosF64(v, tab), tab)
					} else {
						dst[i] = 0
					}
				} else {
					dst[i] = cc * x
				}
			}
		case 4:
			for i := range n {
				x := float64(src[i])
				if x >= d {
					v := a*x + b
					if v > 0 {
						dst[i] = fastExp2F64(g*fastLog2PosF64(v, tab), tab) + e
					} else {
						dst[i] = e
					}
				} else {
					dst[i] = cc*x + f
				}
			}
		default:
			for i := range n {
				dst[i] = c.toLinear(float64(src[i]))
			}
		}
	default:
		for i := range n {
			dst[i] = c.toLinear(float64(src[i]))
		}
	}
}

// applyICCCurveFromLinearF64ToF32 批量将双精度线性输入切片经ICC逆电光曲线写入单精度输出切片
// 入参: c ICC曲线指针, src 双精度源切片, dst 单精度目标切片
func applyICCCurveFromLinearF64ToF32(c *iccCurve, src []float64, dst []float32) {
	n := len(src)
	if n == 0 {
		return
	}
	_ = src[n-1]
	_ = dst[n-1]
	if c.kind == 0 {
		for i := range n {
			dst[i] = float32(src[i])
		}
		return
	}
	for i := range n {
		dst[i] = float32(c.fromLinear(src[i]))
	}
}

// pickICCLUT 按渲染意图从3槽LUT表中选择最匹配管线并在缺失时依次回退至可用槽表
// 入参: tbls 感知、相对色度与饱和度3个槽位的LUT管线数组, intent 目标渲染意图
// 返回: *iccLUTPipeline 选中的LUT管线，全部为空时返回nil
func pickICCLUT(tbls [3]*iccLUTPipeline, intent RenderingIntent) *iccLUTPipeline {
	idx := 0
	switch intent {
	case IntentRelative, IntentAbsolute:
		idx = 1
	case IntentSaturation:
		idx = 2
	}
	if tbls[idx] != nil {
		return tbls[idx]
	}
	for _, fb := range tbls {
		if fb != nil {
			return fb
		}
	}
	return nil
}

// parseCICPColorEncoding 将ICC.1:2022 cicp标签中的ITU-T H.273原色与传递特性代码映射为标准ColorEncoding
// 入参: prim H.273原色编号, tf H.273传递特性编号, intent 渲染意图
// 返回: ColorEncoding 映射得到的枚举色彩编码, bool 是否成功识别为支持的RGB色彩配置
func parseCICPColorEncoding(prim, tf byte, intent RenderingIntent) (ColorEncoding, bool) {
	ce := ColorEncoding{ColorSpace: ColorSpaceRGB, WhitePoint: WhitePointD65, RenderingIntent: intent}
	switch prim {
	case 1:
		ce.Primaries = PrimariesSRGB
	case 9:
		ce.Primaries = PrimariesBT2100
	case 11:
		ce.Primaries = PrimariesP3
		ce.WhitePoint = WhitePointDCI
	case 12:
		ce.Primaries = PrimariesP3
	default:
		return ColorEncoding{}, false
	}
	switch tf {
	case 1, 6, 14, 15:
		ce.TransferFunction = Transfer709
	case 8:
		ce.TransferFunction = TransferLinear
	case 13:
		ce.TransferFunction = TransferSRGB
	case 16:
		ce.TransferFunction = TransferPQ
	case 17:
		ce.TransferFunction = TransferDCI
	case 18:
		ce.TransferFunction = TransferHLG
	default:
		return ColorEncoding{}, false
	}
	return ce, true
}

// iccPCSBatchToXYZD50 批量将归一化ICC PCS通道切片解码为CIE XYZ D50坐标
// 入参: p0, p1, p2 归一化PCS三通道输入, xyzX, xyzY, xyzZ 目标XYZ D50三通道输出, pcs PCS类型, kind LUT标签类型
func iccPCSBatchToXYZD50(p0, p1, p2, xyzX, xyzY, xyzZ []float64, pcs, kind uint8) {
	n := len(xyzX)
	if n == 0 {
		return
	}
	_ = p0[n-1]
	_ = p1[n-1]
	_ = p2[n-1]
	_ = xyzX[n-1]
	_ = xyzY[n-1]
	_ = xyzZ[n-1]
	if pcs == iccPCSXYZ {
		const xyzScale = 65535.0 / 32768.0
		for i := range n {
			xyzX[i] = p0[i] * xyzScale
			xyzY[i] = p1[i] * xyzScale
			xyzZ[i] = p2[i] * xyzScale
		}
		return
	}
	if kind == iccLUTMft2 {
		const lScale = 65535.0 * 100.0 / 65280.0
		const abScale = 65535.0 / 256.0
		for i := range n {
			xyzX[i], xyzY[i], xyzZ[i] = cieLabToXYZD50(p0[i]*lScale, p1[i]*abScale-128.0, p2[i]*abScale-128.0)
		}
		return
	}
	for i := range n {
		xyzX[i], xyzY[i], xyzZ[i] = cieLabToXYZD50(p0[i]*100.0, p1[i]*255.0-128.0, p2[i]*255.0-128.0)
	}
}

// xyzD50BatchToICCPCS 批量将CIE XYZ D50三通道编码为归一化ICC PCS三通道切片
// 入参: xyzX, xyzY, xyzZ 输入XYZ D50三通道, p0, p1, p2 目标归一化PCS三通道, pcs PCS类型, kind LUT标签类型
func xyzD50BatchToICCPCS(xyzX, xyzY, xyzZ, p0, p1, p2 []float64, pcs, kind uint8) {
	n := len(xyzX)
	if n == 0 {
		return
	}
	_ = xyzX[n-1]
	_ = xyzY[n-1]
	_ = xyzZ[n-1]
	_ = p0[n-1]
	_ = p1[n-1]
	_ = p2[n-1]
	if pcs == iccPCSXYZ {
		const invScale = 32768.0 / 65535.0
		for i := range n {
			p0[i] = clamp01(xyzX[i] * invScale)
			p1[i] = clamp01(xyzY[i] * invScale)
			p2[i] = clamp01(xyzZ[i] * invScale)
		}
		return
	}
	if kind == iccLUTMft2 {
		const lScale = 65280.0 / (100.0 * 65535.0)
		const abScale = 256.0 / 65535.0
		for i := range n {
			lStar, aStar, bStar := xyzD50ToCIELab(xyzX[i], xyzY[i], xyzZ[i])
			p0[i] = clamp01(lStar * lScale)
			p1[i] = clamp01((aStar + 128.0) * abScale)
			p2[i] = clamp01((bStar + 128.0) * abScale)
		}
		return
	}
	for i := range n {
		lStar, aStar, bStar := xyzD50ToCIELab(xyzX[i], xyzY[i], xyzZ[i])
		p0[i] = clamp01(lStar / 100.0)
		p1[i] = clamp01((aStar + 128.0) / 255.0)
		p2[i] = clamp01((bStar + 128.0) / 255.0)
	}
}

// applyBPCXYZD50 按Adobe黑点补偿算法在D50 PCS空间内将源黑点线性映射至目标黑点同时保持白点不变
// 入参: xyzX X分量切片, xyzY Y分量切片, xyzZ Z分量切片, srcBP 源黑点亮度Y, dstBP 目标黑点亮度Y
func applyBPCXYZD50(xyzX, xyzY, xyzZ []float64, srcBP, dstBP float64) {
	if math.Abs(srcBP-dstBP) < 1e-6 || srcBP >= 0.5 || dstBP >= 0.5 {
		return
	}
	scale := (1.0 - dstBP) / (1.0 - srcBP)
	off := dstBP - srcBP*scale
	offX := off * iccD50WhiteXYZ[0]
	offY := off * iccD50WhiteXYZ[1]
	offZ := off * iccD50WhiteXYZ[2]
	for i := range xyzX {
		xyzX[i] = xyzX[i]*scale + offX
		xyzY[i] = xyzY[i]*scale + offY
		xyzZ[i] = xyzZ[i]*scale + offZ
	}
}

// iccPCSToXYZD50 将归一化ICC PCS编码值（XYZ或v2/v4 Lab）解码为CIE XYZ D50坐标
// 入参: v 归一化[0,1]PCS三元组, pcs PCS类型（XYZ或Lab）, kind LUT标签类型
// 返回: float64 X分量, float64 Y分量, float64 Z分量
func iccPCSToXYZD50(v [4]float64, pcs uint8, kind uint8) (float64, float64, float64) {
	if pcs == iccPCSXYZ {
		const xyzScale = 65535.0 / 32768.0
		return v[0] * xyzScale, v[1] * xyzScale, v[2] * xyzScale
	}
	var lStar, aStar, bStar float64
	if kind == iccLUTMft2 {
		lStar = v[0] * 65535.0 * 100.0 / 65280.0
		aStar = v[1]*65535.0/256.0 - 128.0
		bStar = v[2]*65535.0/256.0 - 128.0
	} else {
		lStar = v[0] * 100.0
		aStar = v[1]*255.0 - 128.0
		bStar = v[2]*255.0 - 128.0
	}
	return cieLabToXYZD50(lStar, aStar, bStar)
}

// xyzD50ToICCPCS 将CIE XYZ D50坐标编码为归一化[0,1]ICC PCS三元组
// 入参: x X分量, y Y分量, z Z分量, pcs PCS类型（XYZ或Lab）, kind LUT标签类型
// 返回: [4]float64 归一化PCS输入向量
func xyzD50ToICCPCS(x, y, z float64, pcs uint8, kind uint8) [4]float64 {
	if pcs == iccPCSXYZ {
		const invScale = 32768.0 / 65535.0
		return [4]float64{clamp01(x * invScale), clamp01(y * invScale), clamp01(z * invScale)}
	}
	lStar, aStar, bStar := xyzD50ToCIELab(x, y, z)
	if kind == iccLUTMft2 {
		return [4]float64{
			clamp01(lStar * 65280.0 / (100.0 * 65535.0)),
			clamp01((aStar + 128.0) * 256.0 / 65535.0),
			clamp01((bStar + 128.0) * 256.0 / 65535.0),
		}
	}
	return [4]float64{
		clamp01(lStar / 100.0),
		clamp01((aStar + 128.0) / 255.0),
		clamp01((bStar + 128.0) / 255.0),
	}
}

// cieLabToXYZD50 将CIELAB（D50参考白）坐标转换为CIE XYZ D50三刺激值
// 入参: lStar 明度L*, aStar 色度a*, bStar 色度b*
// 返回: float64 X分量, float64 Y分量, float64 Z分量
func cieLabToXYZD50(lStar, aStar, bStar float64) (float64, float64, float64) {
	fy := (lStar + 16.0) / 116.0
	fx := fy + aStar/500.0
	fz := fy - bStar/200.0
	const delta = 6.0 / 29.0
	const factor = 3.0 * delta * delta
	fInv := func(t float64) float64 {
		if t > delta {
			return t * t * t
		}
		return factor * (t - 4.0/29.0)
	}
	return iccD50WhiteXYZ[0] * fInv(fx), iccD50WhiteXYZ[1] * fInv(fy), iccD50WhiteXYZ[2] * fInv(fz)
}

// xyzD50ToCIELab 将CIE XYZ D50三刺激值转换为CIELAB（D50参考白）坐标
// 入参: x X分量, y Y分量, z Z分量
// 返回: float64 明度L*, float64 色度a*, float64 色度b*
func xyzD50ToCIELab(x, y, z float64) (float64, float64, float64) {
	const eps = 216.0 / 24389.0
	const kappa = 24389.0 / 27.0
	f := func(t float64) float64 {
		if t > eps {
			return math.Cbrt(t)
		}
		return (kappa*t + 16.0) / 116.0
	}
	fx := f(x / iccD50WhiteXYZ[0])
	fy := f(y / iccD50WhiteXYZ[1])
	fz := f(z / iccD50WhiteXYZ[2])
	return 116.0*fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)
}

// enumPlanesToXYZD50Buf 将枚举ColorEncoding像素平面经EOTF与色度适配转换至CIE XYZ D50并复用外部临时缓冲与矩阵缓存
// 入参: ce 源枚举色彩编码, planes 输入通道平面切片, numColor 源主色通道数, intent 渲染意图, srcNits 源峰值亮度, oim XYB Opsin逆矩阵, xyzX 输出X分量, xyzY 输出Y分量, xyzZ 输出Z分量, tmp 可选复用的三通道临时缓冲, matCache 可选转换矩阵缓存指针
// 返回: bool 是否成功完成转换
func enumPlanesToXYZD50Buf(ce ColorEncoding, planes [][]float32, numColor int, intent RenderingIntent, srcNits float32, oim OpsinInverseMatrix, xyzX, xyzY, xyzZ []float64, tmp *[3][]float32, matCache **mat3) bool {
	if !ce.WantICC && (ce.ColorSpace == ColorSpaceRGB || ce.ColorSpace == ColorSpaceGray) {
		if ce.WhitePoint == 0 {
			ce.WhitePoint = WhitePointD65
		}
		if ce.ColorSpace == ColorSpaceRGB && ce.Primaries == 0 {
			ce.Primaries = PrimariesSRGB
		}
		if !ce.HaveGamma && ce.TransferFunction == 0 {
			ce.TransferFunction = TransferSRGB
		}
	}
	n := len(xyzX)
	if ce.ColorSpace != ColorSpaceXYB && (ce.ColorSpace == ColorSpaceGray || numColor == 1) {
		var r []float32
		if tmp != nil && len(tmp[0]) >= n {
			r = tmp[0][:n]
		} else {
			r = make([]float32, n)
		}
		copy(r, planes[0])
		applyTransferEOTF(r, nil, nil, ce, srcNits)
		tx, ty, tz := iccD50WhiteXYZ[0], iccD50WhiteXYZ[1], iccD50WhiteXYZ[2]
		if intent == IntentAbsolute {
			tx, ty, tz = xyToXYZ(whitePointXY(ce))
		}
		for i := range n {
			lv := float64(r[i])
			xyzX[i] = lv * tx
			xyzY[i] = lv * ty
			xyzZ[i] = lv * tz
		}
		return true
	}
	if ce.ColorSpace == ColorSpaceXYB && numColor != 3 {
		return false
	}
	var r, g, b []float32
	if tmp != nil && len(tmp[0]) >= n && len(tmp[1]) >= n && len(tmp[2]) >= n {
		r, g, b = tmp[0][:n], tmp[1][:n], tmp[2][:n]
	} else {
		r, g, b = make([]float32, n), make([]float32, n), make([]float32, n)
	}
	copy(r, planes[0])
	copy(g, planes[1])
	copy(b, planes[2])
	if ce.ColorSpace == ColorSpaceXYB {
		if oim == (OpsinInverseMatrix{}) {
			oim = defaultOpsinInverseMatrix
		}
		unscaleXYBPlanes(r, g, b)
		xybToLinearSRGB(r, g, b, oim, srcNits)
		ce = defaultColorEncoding(false)
		ce.TransferFunction = TransferLinear
	} else {
		applyTransferEOTF(r, g, b, ce, srcNits)
	}
	var m mat3
	if matCache != nil && *matCache != nil {
		m = **matCache
	} else {
		rgbXYZ, ok := rgbToXYZMatrix(ce)
		if !ok {
			return false
		}
		m = rgbXYZ
		if intent != IntentAbsolute {
			wx, wy, wz := xyToXYZ(whitePointXY(ce))
			adapt := bradfordAdaptXYZ(wx, wy, wz, iccD50WhiteXYZ[0], iccD50WhiteXYZ[1], iccD50WhiteXYZ[2])
			m = mat3Mul(adapt, rgbXYZ)
		}
		if matCache != nil {
			mc := m
			*matCache = &mc
		}
	}
	if n > 0 {
		ma := mat3F32ToF64Args{r: &r[0], g: &g[0], b: &b[0], x: &xyzX[0], y: &xyzY[0], z: &xyzZ[0], n: int64(n), mat: [9]float64(m)}
		mat3F32ToF64SIMD(&ma)
	}
	return true
}

// enumPlanesFromXYZD50Buf 将CIE XYZ D50坐标经色度适配与OETF转换至枚举ColorEncoding像素平面并优先写入dst复用切片
// 入参: ce 目标枚举色彩编码, intent 渲染意图, dstNits 目标峰值亮度, oim XYB Opsin逆矩阵, xyzX 输入X分量, xyzY 输入Y分量, xyzZ 输入Z分量, dst 可选目标输出切片, matCache 可选逆矩阵缓存指针
// 返回: [][]float32 转换后的目标色彩通道平面, bool 是否成功完成转换
func enumPlanesFromXYZD50Buf(ce ColorEncoding, intent RenderingIntent, dstNits float32, oim OpsinInverseMatrix, xyzX, xyzY, xyzZ []float64, dst [][]float32, matCache **mat3) ([][]float32, bool) {
	if !ce.WantICC && (ce.ColorSpace == ColorSpaceRGB || ce.ColorSpace == ColorSpaceGray) {
		if ce.WhitePoint == 0 {
			ce.WhitePoint = WhitePointD65
		}
		if ce.ColorSpace == ColorSpaceRGB && ce.Primaries == 0 {
			ce.Primaries = PrimariesSRGB
		}
		if !ce.HaveGamma && ce.TransferFunction == 0 {
			ce.TransferFunction = TransferSRGB
		}
	}
	n := len(xyzX)
	if ce.ColorSpace == ColorSpaceGray {
		out := allocCMSOutPlanes(dst, 1, n)
		g := out[0]
		for i := range n {
			g[i] = float32(xyzY[i])
		}
		applyTransferOETF(g, nil, nil, ce, dstNits)
		return out, true
	}
	if ce.ColorSpace == ColorSpaceXYB {
		var toLinMat mat3
		if matCache != nil && *matCache != nil {
			toLinMat = **matCache
		} else {
			toLinMat = xyzD50ToSRGBMat
			if intent == IntentAbsolute {
				if invAbs, ok := mat3Inv(srgbToXYZMat); ok {
					toLinMat = invAbs
				}
			}
			if matCache != nil {
				mc := toLinMat
				*matCache = &mc
			}
		}
		out := allocCMSOutPlanes(dst, 3, n)
		r, g, b := out[0], out[1], out[2]
		if n > 0 {
			ma := mat3F64ToF32Args{x: &xyzX[0], y: &xyzY[0], z: &xyzZ[0], r: &r[0], g: &g[0], b: &b[0], n: int64(n), mat: [9]float64(toLinMat)}
			mat3F64ToF32SIMD(&ma)
		}
		if oim == (OpsinInverseMatrix{}) {
			oim = defaultOpsinInverseMatrix
		}
		xp, yp, bp := linearSRGBToXYB(r, g, b, oim, dstNits)
		scaleXYBPlanes(xp, yp, bp)
		copy(r, xp)
		copy(g, yp)
		copy(b, bp)
		return out, true
	}
	var fromMat mat3
	if matCache != nil && *matCache != nil {
		fromMat = **matCache
	} else {
		rgbXYZ, ok := rgbToXYZMatrix(ce)
		if !ok {
			return nil, false
		}
		m := rgbXYZ
		if intent != IntentAbsolute {
			wx, wy, wz := xyToXYZ(whitePointXY(ce))
			adapt := bradfordAdaptXYZ(wx, wy, wz, iccD50WhiteXYZ[0], iccD50WhiteXYZ[1], iccD50WhiteXYZ[2])
			m = mat3Mul(adapt, rgbXYZ)
		}
		invM, ok := mat3Inv(m)
		if !ok {
			return nil, false
		}
		fromMat = invM
		if matCache != nil {
			mc := fromMat
			*matCache = &mc
		}
	}
	out := allocCMSOutPlanes(dst, 3, n)
	r, g, b := out[0], out[1], out[2]
	if n > 0 {
		ma := mat3F64ToF32Args{x: &xyzX[0], y: &xyzY[0], z: &xyzZ[0], r: &r[0], g: &g[0], b: &b[0], n: int64(n), mat: [9]float64(fromMat)}
		mat3F64ToF32SIMD(&ma)
	}
	applyTransferOETF(r, g, b, ce, dstNits)
	return out, true
}

// allocCMSOutPlanes 复用或分配指定通道数与像素数的CMS输出浮点平面切片
// 入参: dst 可选复用的目标输出切片, ch 所需通道数, n 每通道像素数
// 返回: [][]float32 满足通道数与长度要求的输出平面切片
func allocCMSOutPlanes(dst [][]float32, ch, n int) [][]float32 {
	if len(dst) == ch {
		ok := true
		for c := range ch {
			if len(dst[c]) < n {
				ok = false
				break
			}
		}
		if ok {
			return dst
		}
	}
	out := make([][]float32, ch)
	for c := range ch {
		out[c] = make([]float32, n)
	}
	return out
}

// Transform 按请求配置将输入通道平面经CIE XYZ D50连接空间转换至目标色彩空间，支持ICC v2/v4、CICP、DeviceLink与可选黑点补偿
// 入参: ctx 用于取消控制的上下文, req 色彩转换请求参数
// 返回: [][]float32 转换后的通道平面切片, error 取消、配置非法或转换不支持时返回错误
func (b builtinCMS) Transform(ctx context.Context, req CMSTransformRequest) ([][]float32, error) {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	var srcProf *iccProfileParsed
	if len(req.SrcICC) > 0 {
		var err error
		srcProf, err = parseICCProfileWithOptions(ctx, req.SrcICC, iccLoadA2B)
		if err != nil {
			return nil, err
		}
		if srcProf == nil {
			return nil, formatErr("cms", "invalid source ICC profile")
		}
	}
	var dstProf *iccProfileParsed
	if len(req.DstICC) > 0 {
		var err error
		dstProf, err = parseICCProfileWithOptions(ctx, req.DstICC, iccDestLoadMask(req.DstICC))
		if err != nil {
			return nil, err
		}
		if dstProf == nil {
			return nil, formatErr("cms", "invalid destination ICC profile")
		}
	}
	oim := req.OpsinInverseMatrix
	if oim == (OpsinInverseMatrix{}) {
		oim = defaultOpsinInverseMatrix
	}
	out, ok, err := b.transformWithProfilesCtx(ctx, req.SrcColorEncoding, srcProf, req.DstColorEncoding, dstProf, req.Planes, req.NumColor, req.SrcNits, req.DstNits, oim)
	if err != nil {
		return nil, err
	}
	if !ok {
		return nil, unsupportedErr("cms", "unsupported color transform")
	}
	return out, nil
}

// transformWithContext 按指定亮度标尺与Opsin矩阵执行内置CMS转换并自动应用非绝对意图黑点补偿
// 入参: srcCE 源色彩编码, srcICC 源ICC配置字节, dstCE 目标色彩编码, dstICC 目标ICC配置字节, planes 输入通道平面切片, numColor 源主色通道数, srcNits 源峰值亮度, dstNits 目标峰值亮度, oim XYB Opsin逆矩阵
// 返回: [][]float32 转换后的通道平面切片, bool 是否成功完成色彩转换
func (b builtinCMS) transformWithContext(srcCE ColorEncoding, srcICC []byte, dstCE ColorEncoding, dstICC []byte, planes [][]float32, numColor int, srcNits, dstNits float32, oim OpsinInverseMatrix) ([][]float32, bool) {
	var srcProf *iccProfileParsed
	if len(srcICC) > 0 {
		var err error
		srcProf, err = parseICCProfileWithOptions(context.Background(), srcICC, iccLoadA2B)
		if err != nil || srcProf == nil {
			return nil, false
		}
	}
	var dstProf *iccProfileParsed
	if len(dstICC) > 0 {
		var err error
		dstProf, err = parseICCProfileWithOptions(context.Background(), dstICC, iccDestLoadMask(dstICC))
		if err != nil || dstProf == nil {
			return nil, false
		}
	}
	return b.transformWithProfiles(srcCE, srcProf, dstCE, dstProf, planes, numColor, srcNits, dstNits, oim)
}

// transformWithProfiles 使用已解析的源与目标ICC配置按条带分块执行内置CMS色彩转换
// 入参: srcCE 源色彩编码, srcProf 已解析源ICC配置（可为nil）, dstCE 目标色彩编码, dstProf 已解析目标ICC配置（可为nil）, planes 输入通道平面切片, numColor 源主色通道数, srcNits 源峰值亮度, dstNits 目标峰值亮度, oim XYB Opsin逆矩阵
// 返回: [][]float32 转换后的通道平面切片, bool 是否成功完成色彩转换
func (b builtinCMS) transformWithProfiles(srcCE ColorEncoding, srcProf *iccProfileParsed, dstCE ColorEncoding, dstProf *iccProfileParsed, planes [][]float32, numColor int, srcNits, dstNits float32, oim OpsinInverseMatrix) ([][]float32, bool) {
	out, ok, err := b.transformWithProfilesCtx(context.Background(), srcCE, srcProf, dstCE, dstProf, planes, numColor, srcNits, dstNits, oim)
	return out, ok && err == nil
}

// transformWithProfilesCtx 在Context取消控制下使用已解析的源与目标ICC配置按条带分块执行内置CMS色彩转换
// 入参: ctx 用于取消控制的Context, srcCE 源色彩编码, srcProf 已解析源ICC配置（可为nil）, dstCE 目标色彩编码, dstProf 已解析目标ICC配置（可为nil）, planes 输入通道平面切片, numColor 源主色通道数, srcNits 源峰值亮度, dstNits 目标峰值亮度, oim XYB Opsin逆矩阵
// 返回: [][]float32 转换后的通道平面切片, bool 是否成功完成色彩转换, error Context取消错误
func (b builtinCMS) transformWithProfilesCtx(ctx context.Context, srcCE ColorEncoding, srcProf *iccProfileParsed, dstCE ColorEncoding, dstProf *iccProfileParsed, planes [][]float32, numColor int, srcNits, dstNits float32, oim OpsinInverseMatrix) ([][]float32, bool, error) {
	if err := ctx.Err(); err != nil {
		return nil, false, err
	}
	if (numColor != 1 && numColor != 3 && numColor != 4) || len(planes) < numColor || len(planes[0]) == 0 {
		return nil, false, nil
	}
	n := len(planes[0])
	for c := range numColor {
		if len(planes[c]) < n {
			return nil, false, nil
		}
	}
	isCMYKInput := (srcProf != nil && srcProf.colorSpace == "CMYK") || (srcProf == nil && dstProf != nil && dstProf.isDeviceLink && dstProf.colorSpace == "CMYK")
	if isCMYKInput {
		if (numColor != 3 && numColor != 4) || len(planes) < 4 || len(planes[1]) < n || len(planes[2]) < n || len(planes[3]) < n {
			return nil, false, nil
		}
	} else if numColor == 4 {
		return nil, false, nil
	}
	resolveDefaultNits := func(prof *iccProfileParsed, ce ColorEncoding) float32 {
		if prof != nil && prof.hasCICP {
			switch prof.cicpCE.TransferFunction {
			case TransferHLG:
				return 1000.0
			case TransferPQ:
				return 10000.0
			}
			return 255.0
		}
		if isHDRTransfer(ce) {
			if ce.TransferFunction == TransferPQ {
				return 10000.0
			}
			return 1000.0
		}
		return 255.0
	}
	if srcNits <= 0 {
		srcNits = resolveDefaultNits(srcProf, srcCE)
	}
	if dstNits <= 0 {
		dstNits = resolveDefaultNits(dstProf, dstCE)
	}
	intent := dstCE.RenderingIntent
	if dstProf != nil && dstCE == (ColorEncoding{}) {
		intent = dstProf.intent
	}
	evalDeviceLink := func(linkProf *iccProfileParsed) ([][]float32, bool, error) {
		lut := pickICCLUT(linkProf.a2b, intent)
		if lut == nil || (lut.outCh != 1 && lut.outCh != 3 && lut.outCh != 4) {
			return nil, false, nil
		}
		switch linkProf.colorSpace {
		case "CMYK":
			if len(planes) < 4 || lut.inCh != 4 {
				return nil, false, nil
			}
		case "GRAY":
			if lut.inCh != 1 || numColor != 1 {
				return nil, false, nil
			}
		case "RGB ":
			if lut.inCh != 3 || (numColor != 1 && numColor != 3) {
				return nil, false, nil
			}
		default:
			return nil, false, nil
		}
		switch linkProf.dstSpace {
		case "GRAY":
			if lut.outCh != 1 {
				return nil, false, nil
			}
		case "RGB ":
			if lut.outCh != 3 {
				return nil, false, nil
			}
		case "CMYK":
			if lut.outCh != 4 {
				return nil, false, nil
			}
		default:
			return nil, false, nil
		}
		checkDstCE := dstProf == nil || (dstCE != (ColorEncoding{}) && !dstCE.WantICC)
		if checkDstCE && linkProf.dstSpace == "GRAY" && dstCE.ColorSpace != ColorSpaceGray {
			return nil, false, nil
		}
		if checkDstCE && linkProf.dstSpace == "RGB " && dstCE.ColorSpace == ColorSpaceGray {
			return nil, false, nil
		}
		if linkProf.dstSpace == "CMYK" && dstProf == nil && !dstCE.WantICC {
			return nil, false, nil
		}
		outColor := make([][]float32, lut.outCh)
		for c := range lut.outCh {
			outColor[c] = make([]float32, n)
		}
		const dlChunkSize = 4096
		canBatch := lut.canEvalBatch()
		runLinkChunk := func(start, end int, inBuf, outBuf *[4][]float64) {
			cnt := end - start
			if canBatch {
				if linkProf.colorSpace == "CMYK" {
					for c := range 4 {
						src := planes[c][start:end]
						dst := inBuf[c][:cnt]
						for i := range cnt {
							dst[i] = 1.0 - clamp01(float64(src[i]))
						}
					}
				} else {
					for c := range lut.inCh {
						src := planes[min(c, numColor-1)][start:end]
						dst := inBuf[c][:cnt]
						for i := range cnt {
							dst[i] = clamp01(float64(src[i]))
						}
					}
				}
				lut.evalBatch(*inBuf, *outBuf, cnt)
				for c := range lut.outCh {
					src := outBuf[c][:cnt]
					dst := outColor[c][start:end]
					if linkProf.dstSpace == "CMYK" && lut.outCh == 4 {
						for i := range cnt {
							dst[i] = float32(1.0 - clamp01(src[i]))
						}
					} else {
						for i := range cnt {
							dst[i] = float32(src[i])
						}
					}
				}
				return
			}
			for i := start; i < end; i++ {
				var in [4]float64
				if linkProf.colorSpace == "CMYK" {
					for c := range 4 {
						in[c] = 1.0 - clamp01(float64(planes[c][i]))
					}
				} else {
					for c := range lut.inCh {
						in[c] = clamp01(float64(planes[min(c, numColor-1)][i]))
					}
				}
				res := lut.eval(in)
				for c := range lut.outCh {
					if linkProf.dstSpace == "CMYK" && lut.outCh == 4 {
						outColor[c][i] = float32(1.0 - clamp01(res[c]))
					} else {
						outColor[c][i] = float32(res[c])
					}
				}
			}
		}
		chunks := (n + dlChunkSize - 1) / dlChunkSize
		nw := resolveWorkers(0, chunks)
		if nw <= 1 {
			var inBuf, outBuf [4][]float64
			if canBatch {
				bLen := min(n, dlChunkSize)
				slab := make([]float64, bLen*8)
				for c := range 4 {
					inBuf[c] = slab[c*bLen : (c+1)*bLen]
					outBuf[c] = slab[(c+4)*bLen : (c+5)*bLen]
				}
			}
			for start := 0; start < n; start += dlChunkSize {
				if err := ctx.Err(); err != nil {
					return nil, false, err
				}
				runLinkChunk(start, min(start+dlChunkSize, n), &inBuf, &outBuf)
			}
		} else {
			var next atomic.Int64
			err := runWorkers(ctx, nw, nw, func(runCtx context.Context, _ int) error {
				var inBuf, outBuf [4][]float64
				if canBatch {
					slab := make([]float64, dlChunkSize*8)
					for c := range 4 {
						inBuf[c] = slab[c*dlChunkSize : (c+1)*dlChunkSize]
						outBuf[c] = slab[(c+4)*dlChunkSize : (c+5)*dlChunkSize]
					}
				}
				for {
					if err := runCtx.Err(); err != nil {
						return err
					}
					ci := int(next.Add(1) - 1)
					if ci >= chunks {
						return nil
					}
					start := ci * dlChunkSize
					runLinkChunk(start, min(start+dlChunkSize, n), &inBuf, &outBuf)
				}
			})
			if err != nil {
				return nil, false, err
			}
		}
		extraStart := numColor
		if numColor == 3 && linkProf.colorSpace == "CMYK" && len(planes) > 3 {
			extraStart = 4
		}
		numExtra := len(planes) - extraStart
		outPlanes := make([][]float32, len(outColor)+numExtra)
		copy(outPlanes, outColor)
		for e := range numExtra {
			outPlanes[len(outColor)+e] = append([]float32(nil), planes[extraStart+e]...)
		}
		return outPlanes, true, nil
	}
	if srcProf != nil && srcProf.isDeviceLink {
		if dstProf != nil {
			return nil, false, nil
		}
		return evalDeviceLink(srcProf)
	}
	if dstProf != nil && dstProf.isDeviceLink {
		if srcProf != nil {
			if srcProf.colorSpace != dstProf.colorSpace {
				return nil, false, nil
			}
		} else {
			switch dstProf.colorSpace {
			case "CMYK":
				if len(planes) < 4 {
					return nil, false, nil
				}
			case "GRAY":
				if srcCE.ColorSpace != ColorSpaceGray && numColor != 1 {
					return nil, false, nil
				}
			case "RGB ":
				if srcCE.ColorSpace == ColorSpaceGray {
					return nil, false, nil
				}
			default:
				return nil, false, nil
			}
		}
		return evalDeviceLink(dstProf)
	}
	isAbsNits := func(prof *iccProfileParsed, ce ColorEncoding) bool {
		if prof != nil && prof.hasCICP {
			return isHDRTransfer(prof.cicpCE)
		}
		return isHDRTransfer(ce) || (!ce.WantICC && ce.ColorSpace == ColorSpaceXYB)
	}
	scaleNits := 1.0
	if srcNits != dstNits && (isAbsNits(srcProf, srcCE) || isAbsNits(dstProf, dstCE)) {
		scaleNits = float64(srcNits) / float64(dstNits)
	}
	useBPC := b.bpc && intent != IntentAbsolute && (srcProf != nil || dstProf != nil)
	srcBP := 0.0
	dstBP := 0.0
	if useBPC {
		if srcProf != nil {
			srcBP = srcProf.blackPointYForDir(intent, false)
		}
		if dstProf != nil {
			dstBP = dstProf.blackPointYForDir(intent, true)
		}
	}
	const chunkSize = 4096
	bufLen := min(n, chunkSize)
	inChCount := numColor
	if isCMYKInput && inChCount < 4 {
		inChCount = 4
	}
	needTmp := srcProf == nil || srcProf.hasCICP
	needCLUTWork := (srcProf != nil && pickICCLUT(srcProf.a2b, intent) != nil) || (dstProf != nil && pickICCLUT(dstProf.b2a, intent) != nil)
	allocWorkerBufs := func(sz int) ([]float64, []float64, []float64, [3][]float32, *[8][]float64, [][]float32) {
		xyzSlab := make([]float64, sz*3)
		var tb [3][]float32
		if needTmp {
			tSlab := make([]float32, sz*3)
			tb[0], tb[1], tb[2] = tSlab[:sz], tSlab[sz:sz*2], tSlab[sz*2:sz*3]
		}
		var cw *[8][]float64
		if needCLUTWork {
			cSlab := make([]float64, sz*8)
			var w [8][]float64
			for c := range 8 {
				w[c] = cSlab[c*sz : (c+1)*sz]
			}
			cw = &w
		}
		return xyzSlab[:sz], xyzSlab[sz : sz*2], xyzSlab[sz*2 : sz*3], tb, cw, make([][]float32, inChCount)
	}
	if err := ctx.Err(); err != nil {
		return nil, false, err
	}
	var srcMatCache *mat3
	var dstMatCache *mat3
	xyzX, xyzY, xyzZ, tmpBuf, clutWork, chunkIn := allocWorkerBufs(bufLen)
	firstEnd := bufLen
	for c := range inChCount {
		chunkIn[c] = planes[c][:firstEnd]
	}
	cx0, cy0, cz0 := xyzX[:firstEnd], xyzY[:firstEnd], xyzZ[:firstEnd]
	if srcProf != nil {
		if !srcProf.toXYZD50WithNitsBuf(chunkIn, numColor, intent, srcNits, cx0, cy0, cz0, &tmpBuf, &srcMatCache, clutWork) {
			return nil, false, nil
		}
	} else {
		if !enumPlanesToXYZD50Buf(srcCE, chunkIn, numColor, intent, srcNits, oim, cx0, cy0, cz0, &tmpBuf, &srcMatCache) {
			return nil, false, nil
		}
	}
	if scaleNits != 1.0 {
		if useBPC && srcBP > 0 {
			applyBPCXYZD50(cx0, cy0, cz0, srcBP, 0)
		}
		for i := range firstEnd {
			cx0[i] *= scaleNits
			cy0[i] *= scaleNits
			cz0[i] *= scaleNits
		}
		if useBPC && dstBP > 0 {
			applyBPCXYZD50(cx0, cy0, cz0, 0, dstBP)
		}
	} else if useBPC {
		applyBPCXYZD50(cx0, cy0, cz0, srcBP, dstBP)
	}
	var firstOut [][]float32
	var ok bool
	if dstProf != nil {
		firstOut, ok = dstProf.fromXYZD50WithNitsBuf(cx0, cy0, cz0, intent, dstNits, nil, &dstMatCache, clutWork)
	} else {
		firstOut, ok = enumPlanesFromXYZD50Buf(dstCE, intent, dstNits, oim, cx0, cy0, cz0, nil, &dstMatCache)
	}
	if !ok {
		return nil, false, nil
	}
	var outColor [][]float32
	if firstEnd == n {
		outColor = firstOut
	} else {
		outColor = make([][]float32, len(firstOut))
		for c := range firstOut {
			outColor[c] = make([]float32, n)
			copy(outColor[c][:firstEnd], firstOut[c])
		}
		remChunks := (n - firstEnd + chunkSize - 1) / chunkSize
		nw := resolveWorkers(0, remChunks)
		runChunk := func(start, end int, wx, wy, wz []float64, wt *[3][]float32, wc *[8][]float64, wIn, wOut [][]float32, sm, dm *mat3) bool {
			cnt := end - start
			for c := range inChCount {
				wIn[c] = planes[c][start:end]
			}
			cx, cy, cz := wx[:cnt], wy[:cnt], wz[:cnt]
			smPtr, dmPtr := sm, dm
			if srcProf != nil {
				if !srcProf.toXYZD50WithNitsBuf(wIn, numColor, intent, srcNits, cx, cy, cz, wt, &smPtr, wc) {
					return false
				}
			} else {
				if !enumPlanesToXYZD50Buf(srcCE, wIn, numColor, intent, srcNits, oim, cx, cy, cz, wt, &smPtr) {
					return false
				}
			}
			if scaleNits != 1.0 {
				if useBPC && srcBP > 0 {
					applyBPCXYZD50(cx, cy, cz, srcBP, 0)
				}
				for i := range cnt {
					cx[i] *= scaleNits
					cy[i] *= scaleNits
					cz[i] *= scaleNits
				}
				if useBPC && dstBP > 0 {
					applyBPCXYZD50(cx, cy, cz, 0, dstBP)
				}
			} else if useBPC {
				applyBPCXYZD50(cx, cy, cz, srcBP, dstBP)
			}
			for c := range outColor {
				wOut[c] = outColor[c][start:end]
			}
			var chunkOut [][]float32
			var cok bool
			if dstProf != nil {
				chunkOut, cok = dstProf.fromXYZD50WithNitsBuf(cx, cy, cz, intent, dstNits, wOut, &dmPtr, wc)
			} else {
				chunkOut, cok = enumPlanesFromXYZD50Buf(dstCE, intent, dstNits, oim, cx, cy, cz, wOut, &dmPtr)
			}
			if !cok {
				return false
			}
			if len(wOut) != len(chunkOut) || &chunkOut[0][0] != &wOut[0][0] {
				for c := range chunkOut {
					copy(outColor[c][start:end], chunkOut[c])
				}
			}
			return true
		}
		if nw <= 1 {
			chunkOutBuf := make([][]float32, len(outColor))
			for start := firstEnd; start < n; start += chunkSize {
				if err := ctx.Err(); err != nil {
					return nil, false, err
				}
				if !runChunk(start, min(start+chunkSize, n), xyzX, xyzY, xyzZ, &tmpBuf, clutWork, chunkIn, chunkOutBuf, srcMatCache, dstMatCache) {
					return nil, false, nil
				}
			}
		} else {
			var next atomic.Int64
			err := runWorkers(ctx, nw, nw, func(runCtx context.Context, _ int) error {
				wx, wy, wz, wt, wc, wIn := allocWorkerBufs(chunkSize)
				wOut := make([][]float32, len(outColor))
				for {
					if err := runCtx.Err(); err != nil {
						return err
					}
					ci := int(next.Add(1) - 1)
					if ci >= remChunks {
						return nil
					}
					start := firstEnd + ci*chunkSize
					if !runChunk(start, min(start+chunkSize, n), wx, wy, wz, &wt, wc, wIn, wOut, srcMatCache, dstMatCache) {
						return errCMSChunkUnsupported
					}
				}
			})
			if err != nil {
				if errors.Is(err, errCMSChunkUnsupported) {
					return nil, false, nil
				}
				return nil, false, err
			}
		}
	}
	extraStart := numColor
	if numColor == 3 && srcProf != nil && srcProf.colorSpace == "CMYK" && len(planes) > 3 {
		extraStart = 4
	}
	numExtra := len(planes) - extraStart
	outPlanes := make([][]float32, len(outColor)+numExtra)
	copy(outPlanes, outColor)
	for e := range numExtra {
		outPlanes[len(outColor)+e] = append([]float32(nil), planes[extraStart+e]...)
	}
	return outPlanes, true, nil
}

// evalCLUT 对多维查找表执行插值，3维CLUT采用高精度四面体插值，其余维度采用多线性插值
// 入参: in 归一化[0,1]输入通道向量
// 返回: [4]float64 插值后的输出通道向量
func (p *iccLUTPipeline) evalCLUT(in [4]float64) [4]float64 {
	var out [4]float64
	if p.inCh == 3 {
		return p.evalCLUT3DTetrahedral(in)
	}
	var idx0, idx1 [4]int
	var frac [4]float64
	for d := range p.inCh {
		g := p.grid[d]
		x := clamp01(in[d]) * float64(g-1)
		i0 := min(int(math.Floor(x)), g-1)
		if i0 >= g-1 {
			idx0[d] = i0
			idx1[d] = i0
			frac[d] = 0
		} else {
			idx0[d] = i0
			idx1[d] = i0 + 1
			frac[d] = x - float64(i0)
		}
	}
	var strides [4]int
	st := p.outCh
	for d := p.inCh - 1; d >= 0; d-- {
		strides[d] = st
		st *= p.grid[d]
	}
	corners := 1 << p.inCh
	for mask := range corners {
		w := 1.0
		off := 0
		for d := range p.inCh {
			if (mask>>d)&1 != 0 {
				w *= frac[d]
				off += idx1[d] * strides[d]
			} else {
				w *= 1.0 - frac[d]
				off += idx0[d] * strides[d]
			}
		}
		if w == 0 {
			continue
		}
		for c := range p.outCh {
			out[c] += p.clutData[off+c] * w
		}
	}
	return out
}

// evalCLUT3DTetrahedral 对3维ICC查找表执行标准6四面体剖分插值以提升灰轴与边界精度
// 入参: in 归一化[0,1]三维输入向量
// 返回: [4]float64 四面体插值结果
func (p *iccLUTPipeline) evalCLUT3DTetrahedral(in [4]float64) [4]float64 {
	var out [4]float64
	g0, g1, g2 := p.grid[0], p.grid[1], p.grid[2]
	x0 := clamp01(in[0]) * float64(g0-1)
	x1 := clamp01(in[1]) * float64(g1-1)
	x2 := clamp01(in[2]) * float64(g2-1)
	i0 := min(int(math.Floor(x0)), g0-1)
	i1 := min(int(math.Floor(x1)), g1-1)
	i2 := min(int(math.Floor(x2)), g2-1)
	j0 := min(i0+1, g0-1)
	j1 := min(i1+1, g1-1)
	j2 := min(i2+1, g2-1)
	fx := x0 - float64(i0)
	fy := x1 - float64(i1)
	fz := x2 - float64(i2)
	s2 := p.outCh
	s1 := g2 * s2
	s0 := g1 * s1
	base := i0*s0 + i1*s1 + i2*s2
	dx := (j0 - i0) * s0
	dy := (j1 - i1) * s1
	dz := (j2 - i2) * s2
	var o1, o2 int
	var w0, w1, w2, w3 float64
	if fx >= fy {
		if fy >= fz {
			w0, w1, w2, w3 = 1-fx, fx-fy, fy-fz, fz
			o1, o2 = dx, dx+dy
		} else if fx >= fz {
			w0, w1, w2, w3 = 1-fx, fx-fz, fz-fy, fy
			o1, o2 = dx, dx+dz
		} else {
			w0, w1, w2, w3 = 1-fz, fz-fx, fx-fy, fy
			o1, o2 = dz, dx+dz
		}
	} else {
		if fz > fy {
			w0, w1, w2, w3 = 1-fz, fz-fy, fy-fx, fx
			o1, o2 = dz, dy+dz
		} else if fz > fx {
			w0, w1, w2, w3 = 1-fy, fy-fz, fz-fx, fx
			o1, o2 = dy, dy+dz
		} else {
			w0, w1, w2, w3 = 1-fy, fy-fx, fx-fz, fz
			o1, o2 = dy, dx+dy
		}
	}
	o3 := dx + dy + dz
	for c := range p.outCh {
		out[c] = p.clutData[base+c]*w0 + p.clutData[base+o1+c]*w1 + p.clutData[base+o2+c]*w2 + p.clutData[base+o3+c]*w3
	}
	return out
}

// eval 对单个像素向量执行完整的ICC CLUT查找表管线变换
// 入参: in 归一化输入通道向量
// 返回: [4]float64 归一化输出通道向量
func (p *iccLUTPipeline) eval(in [4]float64) [4]float64 {
	v := in
	switch p.kind {
	case iccLUTMft1, iccLUTMft2:
		if p.hasMat {
			v[0], v[1], v[2] = mat3Vec(p.mat, v[0], v[1], v[2])
			v[0], v[1], v[2] = clamp01(v[0]), clamp01(v[1]), clamp01(v[2])
		}
		for c := range p.inCh {
			v[c] = p.inCurves[c].toLinear(v[c])
		}
		v = p.evalCLUT(v)
		for c := range p.outCh {
			v[c] = p.outCurves[c].toLinear(v[c])
		}
	case iccLUTMAB:
		if len(p.inCurves) == p.inCh {
			for c := range p.inCh {
				v[c] = p.inCurves[c].toLinear(clamp01(v[c]))
			}
		}
		if len(p.clutData) > 0 {
			v = p.evalCLUT(v)
		}
		if len(p.mCurves) == p.outCh {
			for c := range p.outCh {
				v[c] = p.mCurves[c].toLinear(clamp01(v[c]))
			}
		}
		if p.hasMat {
			x, y, z := mat3Vec(p.mat, v[0], v[1], v[2])
			v[0], v[1], v[2] = clamp01(x+p.matOff[0]), clamp01(y+p.matOff[1]), clamp01(z+p.matOff[2])
		}
		for c := range p.outCh {
			v[c] = p.outCurves[c].toLinear(clamp01(v[c]))
		}
	case iccLUTMBA:
		for c := range p.inCh {
			v[c] = p.inCurves[c].toLinear(clamp01(v[c]))
		}
		if p.hasMat {
			x, y, z := mat3Vec(p.mat, v[0], v[1], v[2])
			v[0], v[1], v[2] = clamp01(x+p.matOff[0]), clamp01(y+p.matOff[1]), clamp01(z+p.matOff[2])
		}
		if len(p.mCurves) == p.inCh {
			for c := range p.inCh {
				v[c] = p.mCurves[c].toLinear(clamp01(v[c]))
			}
		}
		if len(p.clutData) > 0 {
			v = p.evalCLUT(v)
		}
		if len(p.outCurves) == p.outCh {
			for c := range p.outCh {
				v[c] = p.outCurves[c].toLinear(clamp01(v[c]))
			}
		}
	}
	return v
}

// canEvalBatch 判断当前CLUT管线是否满足3D或4D批量SIMD插值路径条件
// 返回: bool 可执行批量SIMD求值时返回true
func (p *iccLUTPipeline) canEvalBatch() bool {
	if (p.inCh != 3 && p.inCh != 4) || (p.outCh != 3 && p.outCh != 4) {
		return false
	}
	if len(p.clutData) > 0 && p.outCh == 3 && cap(p.clutData) <= len(p.clutData) {
		return false
	}
	return true
}

// evalCLUTBatch 按通道平面批量调用3D四面体或4D张量积SIMD核执行CLUT插值
// 入参: in 归一化输入通道切片组, out 目标输出通道切片组, n 像素数量
func (p *iccLUTPipeline) evalCLUTBatch(in, out [4][]float64, n int) {
	if n <= 0 {
		return
	}
	if p.inCh == 3 {
		s2 := p.outCh
		s1 := p.grid[2] * s2
		s0 := p.grid[1] * s1
		var out3 *float64
		if p.outCh == 4 {
			out3 = &out[3][0]
		}
		args := clut3DF64Args{
			in0:   &in[0][0],
			in1:   &in[1][0],
			in2:   &in[2][0],
			out0:  &out[0][0],
			out1:  &out[1][0],
			out2:  &out[2][0],
			out3:  out3,
			clut:  &p.clutData[0],
			n:     int64(n),
			g0:    int64(p.grid[0]),
			g1:    int64(p.grid[1]),
			g2:    int64(p.grid[2]),
			s0:    int64(s0),
			s1:    int64(s1),
			s2:    int64(s2),
			outCh: int64(p.outCh),
		}
		clut3DTetraF64SIMD(&args)
		return
	}
	s3 := p.outCh
	s2 := p.grid[3] * s3
	s1 := p.grid[2] * s2
	s0 := p.grid[1] * s1
	var out3 *float64
	if p.outCh == 4 {
		out3 = &out[3][0]
	}
	args := clut4DF64Args{
		in0:   &in[0][0],
		in1:   &in[1][0],
		in2:   &in[2][0],
		in3:   &in[3][0],
		out0:  &out[0][0],
		out1:  &out[1][0],
		out2:  &out[2][0],
		out3:  out3,
		clut:  &p.clutData[0],
		n:     int64(n),
		g0:    int64(p.grid[0]),
		g1:    int64(p.grid[1]),
		g2:    int64(p.grid[2]),
		g3:    int64(p.grid[3]),
		s0:    int64(s0),
		s1:    int64(s1),
		s2:    int64(s2),
		s3:    int64(s3),
		outCh: int64(p.outCh),
	}
	clut4DF64SIMD(&args)
}

// evalBatch 按通道平面批量执行完整的ICC CLUT查找表管线变换
// 入参: in 归一化输入通道切片组（原地可用作工作缓冲）, out 目标输出通道切片组, n 像素数量
func (p *iccLUTPipeline) evalBatch(in, out [4][]float64, n int) {
	if n <= 0 {
		return
	}
	switch p.kind {
	case iccLUTMft1, iccLUTMft2:
		if p.hasMat {
			ma := mat3F64Args{x: &in[0][0], y: &in[1][0], z: &in[2][0], n: int64(n), mat: [9]float64(p.mat)}
			mat3F64InPlaceSIMD(&ma)
			for c := range 3 {
				s := in[c][:n]
				for i := range n {
					s[i] = clamp01(s[i])
				}
			}
		}
		for c := range p.inCh {
			applyICCCurveToLinearF64(&p.inCurves[c], in[c][:n], false)
		}
		p.evalCLUTBatch(in, out, n)
		for c := range p.outCh {
			applyICCCurveToLinearF64(&p.outCurves[c], out[c][:n], false)
		}
	case iccLUTMAB:
		if len(p.inCurves) == p.inCh {
			for c := range p.inCh {
				applyICCCurveToLinearF64(&p.inCurves[c], in[c][:n], true)
			}
		}
		if len(p.clutData) > 0 {
			p.evalCLUTBatch(in, out, n)
		} else {
			copyCh := min(p.inCh, p.outCh)
			for c := range copyCh {
				copy(out[c][:n], in[c][:n])
			}
			for c := copyCh; c < p.outCh; c++ {
				clear(out[c][:n])
			}
		}
		if len(p.mCurves) == p.outCh {
			for c := range p.outCh {
				applyICCCurveToLinearF64(&p.mCurves[c], out[c][:n], true)
			}
		}
		if p.hasMat {
			ma := mat3F64Args{x: &out[0][0], y: &out[1][0], z: &out[2][0], n: int64(n), mat: [9]float64(p.mat)}
			mat3F64InPlaceSIMD(&ma)
			for c := range 3 {
				s := out[c][:n]
				off := p.matOff[c]
				for i := range n {
					s[i] = clamp01(s[i] + off)
				}
			}
		}
		for c := range p.outCh {
			applyICCCurveToLinearF64(&p.outCurves[c], out[c][:n], true)
		}
	case iccLUTMBA:
		for c := range p.inCh {
			applyICCCurveToLinearF64(&p.inCurves[c], in[c][:n], true)
		}
		if p.hasMat {
			ma := mat3F64Args{x: &in[0][0], y: &in[1][0], z: &in[2][0], n: int64(n), mat: [9]float64(p.mat)}
			mat3F64InPlaceSIMD(&ma)
			for c := range 3 {
				s := in[c][:n]
				off := p.matOff[c]
				for i := range n {
					s[i] = clamp01(s[i] + off)
				}
			}
		}
		if len(p.mCurves) == p.inCh {
			for c := range p.inCh {
				applyICCCurveToLinearF64(&p.mCurves[c], in[c][:n], true)
			}
		}
		if len(p.clutData) > 0 {
			p.evalCLUTBatch(in, out, n)
		} else {
			copyCh := min(p.inCh, p.outCh)
			for c := range copyCh {
				copy(out[c][:n], in[c][:n])
			}
			for c := copyCh; c < p.outCh; c++ {
				clear(out[c][:n])
			}
		}
		if len(p.outCurves) == p.outCh {
			for c := range p.outCh {
				applyICCCurveToLinearF64(&p.outCurves[c], out[c][:n], true)
			}
		}
	}
}

// blackPointYForDir 按源或目标方向与渲染意图估算ICC配置的D50 PCS黑点亮度Y用于Adobe黑点补偿
// 入参: intent 渲染意图, isDst 是否作为目标配置文件
// 返回: float64 归一化黑点亮度Y（位于[0,0.5]区间）
func (p *iccProfileParsed) blackPointYForDir(intent RenderingIntent, isDst bool) float64 {
	if p.hasCICP && isHDRTransfer(p.cicpCE) {
		return 0
	}
	if isDst && intent == IntentPerceptual && p.version >= 4 && p.b2a[0] != nil {
		return 0.0034731
	}
	a2b := pickICCLUT(p.a2b, intent)
	if (intent == IntentRelative || intent == IntentAbsolute) && p.a2b[1] == nil && p.mtrc != nil {
		a2b = nil
	}
	if a2b != nil && a2b.outCh == 3 {
		if intent == IntentPerceptual && p.version >= 4 && p.a2b[0] != nil {
			return 0.0034731
		}
		b2a := pickICCLUT(p.b2a, intent)
		if (intent == IntentRelative || intent == IntentAbsolute) && p.b2a[1] == nil && p.mtrc != nil {
			b2a = nil
		}
		if b2a != nil && b2a.inCh == 3 && b2a.outCh == a2b.inCh {
			minY := 1.0
			for step := range 26 {
				lStar := float64(step) * 2.0
				lx := (lStar + 16.0) / 116.0
				yRef := lx * lx * lx
				if lStar <= 8.0 {
					yRef = lStar / 903.2962962962963
				}
				pcsIn := xyzD50ToICCPCS(yRef*iccD50WhiteXYZ[0], yRef*iccD50WhiteXYZ[1], yRef*iccD50WhiteXYZ[2], b2a.pcs, b2a.kind)
				dev := b2a.eval(pcsIn)
				pcsOut := a2b.eval(dev)
				_, y, _ := iccPCSToXYZD50(pcsOut, a2b.pcs, a2b.kind)
				if y >= 0 && y < minY {
					minY = y
				}
			}
			if minY < 0.5 {
				if minY <= 1e-6 {
					return 0
				}
				return minY
			}
		}
		var blackIn [4]float64
		if p.colorSpace == "CMYK" {
			blackIn = [4]float64{1, 1, 1, 1}
		}
		out := a2b.eval(blackIn)
		_, y, _ := iccPCSToXYZD50(out, a2b.pcs, a2b.kind)
		if y < 0.5 {
			if y <= 1e-6 {
				return 0
			}
			return y
		}
	}
	if p.mtrc != nil {
		var y float64
		if p.mtrc.isGray {
			y = p.mtrc.trc[0].toLinear(0)
		} else {
			lr := p.mtrc.trc[0].toLinear(0)
			lg := p.mtrc.trc[1].toLinear(0)
			lb := p.mtrc.trc[2].toLinear(0)
			_, y, _ = mat3Vec(p.rgbToXYZD50, lr, lg, lb)
		}
		if y > 1e-6 && y < 0.5 {
			return y
		}
		return 0
	}
	if p.hasBkpt && p.bkpt[1] > 0 && p.bkpt[1] < 0.5 {
		return p.bkpt[1]
	}
	return 0
}

// toXYZD50WithNitsBuf 将源ICC设备像素平面转换至CIE XYZ D50连接空间，复用外部缓冲与矩阵缓存以减少分块堆分配
// 入参: planes 输入通道平面切片, numColor 源主色通道数, intent 渲染意图, srcNits 源峰值亮度, xyzX 输出X分量, xyzY 输出Y分量, xyzZ 输出Z分量, tmp 可选复用的三通道临时缓冲, matCache 可选枚举源矩阵缓存指针, clutWork 可选复用的CLUT工作缓冲
// 返回: bool 是否成功完成转换
func (p *iccProfileParsed) toXYZD50WithNitsBuf(planes [][]float32, numColor int, intent RenderingIntent, srcNits float32, xyzX, xyzY, xyzZ []float64, tmp *[3][]float32, matCache **mat3, clutWork *[8][]float64) bool {
	if p.hasCICP && (numColor == 3 || numColor == 1) && (isHDRTransfer(p.cicpCE) || (p.mtrc == nil && pickICCLUT(p.a2b, intent) == nil)) {
		return enumPlanesToXYZD50Buf(p.cicpCE, planes, numColor, intent, srcNits, defaultOpsinInverseMatrix, xyzX, xyzY, xyzZ, tmp, matCache)
	}
	return p.toXYZD50Work(planes, numColor, intent, xyzX, xyzY, xyzZ, clutWork)
}

// fromXYZD50WithNitsBuf 将CIE XYZ D50连接空间像素转换至目标ICC设备色彩空间平面，优先原地写入dst并复用矩阵缓存
// 入参: xyzX 输入X分量, xyzY 输入Y分量, xyzZ 输入Z分量, intent 渲染意图, dstNits 目标峰值亮度, dst 可选目标输出切片, matCache 可选枚举目标矩阵缓存指针, clutWork 可选复用的CLUT工作缓冲
// 返回: [][]float32 目标设备色彩通道平面, bool 是否成功完成转换
func (p *iccProfileParsed) fromXYZD50WithNitsBuf(xyzX, xyzY, xyzZ []float64, intent RenderingIntent, dstNits float32, dst [][]float32, matCache **mat3, clutWork *[8][]float64) ([][]float32, bool) {
	if p.hasCICP && (isHDRTransfer(p.cicpCE) || (p.mtrc == nil && pickICCLUT(p.b2a, intent) == nil)) {
		return enumPlanesFromXYZD50Buf(p.cicpCE, intent, dstNits, defaultOpsinInverseMatrix, xyzX, xyzY, xyzZ, dst, matCache)
	}
	return p.fromXYZD50Work(xyzX, xyzY, xyzZ, intent, dst, clutWork)
}

// toXYZD50 将源ICC设备像素平面转换至CIE XYZ D50连接空间
// 入参: planes 输入通道平面切片, numColor 源主色通道数, intent 渲染意图, xyzX 输出X分量, xyzY 输出Y分量, xyzZ 输出Z分量
// 返回: bool 是否成功完成转换
func (p *iccProfileParsed) toXYZD50(planes [][]float32, numColor int, intent RenderingIntent, xyzX, xyzY, xyzZ []float64) bool {
	return p.toXYZD50Work(planes, numColor, intent, xyzX, xyzY, xyzZ, nil)
}

// toXYZD50Work 使用可选复用的CLUT工作缓冲与SIMD核将源ICC设备像素平面转换至CIE XYZ D50连接空间
// 入参: planes 输入通道平面切片, numColor 源主色通道数, intent 渲染意图, xyzX 输出X分量, xyzY 输出Y分量, xyzZ 输出Z分量, clutWork 可选复用的8通道CLUT工作缓冲
// 返回: bool 是否成功完成转换
func (p *iccProfileParsed) toXYZD50Work(planes [][]float32, numColor int, intent RenderingIntent, xyzX, xyzY, xyzZ []float64, clutWork *[8][]float64) bool {
	n := len(xyzX)
	lut := pickICCLUT(p.a2b, intent)
	if (intent == IntentRelative || intent == IntentAbsolute) && p.a2b[1] == nil && p.mtrc != nil {
		lut = nil
	}
	if lut != nil {
		if lut.outCh != 3 {
			return false
		}
		getWork := func() ([4][]float64, [4][]float64) {
			if clutWork != nil && len(clutWork[0]) >= n {
				return [4][]float64{clutWork[0][:n], clutWork[1][:n], clutWork[2][:n], clutWork[3][:n]},
					[4][]float64{clutWork[4][:n], clutWork[5][:n], clutWork[6][:n], clutWork[7][:n]}
			}
			slab := make([]float64, n*8)
			return [4][]float64{slab[:n], slab[n : n*2], slab[n*2 : n*3], slab[n*3 : n*4]},
				[4][]float64{slab[n*4 : n*5], slab[n*5 : n*6], slab[n*6 : n*7], slab[n*7 : n*8]}
		}
		switch p.colorSpace {
		case "CMYK":
			if len(planes) < 4 || lut.inCh != 4 {
				return false
			}
			if n > 0 && lut.canEvalBatch() {
				inBuf, outBuf := getWork()
				for c := range 4 {
					src := planes[c][:n]
					dst := inBuf[c]
					for i := range n {
						dst[i] = 1.0 - clamp01(float64(src[i]))
					}
				}
				lut.evalBatch(inBuf, outBuf, n)
				iccPCSBatchToXYZD50(outBuf[0], outBuf[1], outBuf[2], xyzX, xyzY, xyzZ, lut.pcs, lut.kind)
			} else {
				for i := range n {
					in := [4]float64{
						1.0 - clamp01(float64(planes[0][i])),
						1.0 - clamp01(float64(planes[1][i])),
						1.0 - clamp01(float64(planes[2][i])),
						1.0 - clamp01(float64(planes[3][i])),
					}
					out := lut.eval(in)
					xyzX[i], xyzY[i], xyzZ[i] = iccPCSToXYZD50(out, lut.pcs, lut.kind)
				}
			}
		case "GRAY":
			if lut.inCh != 1 || numColor < 1 {
				return false
			}
			for i := range n {
				in := [4]float64{clamp01(float64(planes[0][i]))}
				out := lut.eval(in)
				xyzX[i], xyzY[i], xyzZ[i] = iccPCSToXYZD50(out, lut.pcs, lut.kind)
			}
		case "RGB ":
			if lut.inCh != 3 || numColor < 1 {
				return false
			}
			if n > 0 && lut.canEvalBatch() {
				inBuf, outBuf := getWork()
				for c := range 3 {
					src := planes[min(c, numColor-1)][:n]
					dst := inBuf[c]
					for i := range n {
						dst[i] = clamp01(float64(src[i]))
					}
				}
				lut.evalBatch(inBuf, outBuf, n)
				iccPCSBatchToXYZD50(outBuf[0], outBuf[1], outBuf[2], xyzX, xyzY, xyzZ, lut.pcs, lut.kind)
			} else {
				for i := range n {
					var in [4]float64
					for c := range 3 {
						srcC := min(c, numColor-1)
						in[c] = clamp01(float64(planes[srcC][i]))
					}
					out := lut.eval(in)
					xyzX[i], xyzY[i], xyzZ[i] = iccPCSToXYZD50(out, lut.pcs, lut.kind)
				}
			}
		default:
			return false
		}
		p.applyAbsIntentSrc(intent, xyzX, xyzY, xyzZ)
		return true
	}
	if p.mtrc == nil {
		return false
	}
	if p.mtrc.isGray {
		for i := range n {
			lv := p.mtrc.trc[0].toLinear(float64(planes[0][i]))
			xyzX[i] = lv * iccD50WhiteXYZ[0]
			xyzY[i] = lv * iccD50WhiteXYZ[1]
			xyzZ[i] = lv * iccD50WhiteXYZ[2]
		}
		p.applyAbsIntentSrc(intent, xyzX, xyzY, xyzZ)
		return true
	}
	if n > 0 {
		p0 := planes[0][:n]
		p1 := planes[min(1, numColor-1)][:n]
		p2 := planes[min(2, numColor-1)][:n]
		applyICCCurveToLinearF32ToF64(&p.mtrc.trc[0], p0, xyzX)
		applyICCCurveToLinearF32ToF64(&p.mtrc.trc[1], p1, xyzY)
		applyICCCurveToLinearF32ToF64(&p.mtrc.trc[2], p2, xyzZ)
		ma := mat3F64Args{x: &xyzX[0], y: &xyzY[0], z: &xyzZ[0], n: int64(n), mat: [9]float64(p.rgbToXYZD50)}
		mat3F64InPlaceSIMD(&ma)
	}
	p.applyAbsIntentSrc(intent, xyzX, xyzY, xyzZ)
	return true
}

// fromXYZD50Buf 将CIE XYZ D50连接空间像素转换至目标ICC设备色彩空间平面并优先写入dst复用切片
// 入参: xyzX 输入X分量, xyzY 输入Y分量, xyzZ 输入Z分量, intent 渲染意图, dst 可选目标输出切片
// 返回: [][]float32 目标设备色彩通道平面, bool 是否成功完成转换
func (p *iccProfileParsed) fromXYZD50Buf(xyzX, xyzY, xyzZ []float64, intent RenderingIntent, dst [][]float32) ([][]float32, bool) {
	return p.fromXYZD50Work(xyzX, xyzY, xyzZ, intent, dst, nil)
}

// fromXYZD50Work 使用可选复用的CLUT工作缓冲与SIMD核将CIE XYZ D50连接空间像素转换至目标ICC设备色彩空间平面
// 入参: xyzX 输入X分量, xyzY 输入Y分量, xyzZ 输入Z分量, intent 渲染意图, dst 可选目标输出切片, clutWork 可选复用的8通道CLUT工作缓冲
// 返回: [][]float32 目标设备色彩通道平面, bool 是否成功完成转换
func (p *iccProfileParsed) fromXYZD50Work(xyzX, xyzY, xyzZ []float64, intent RenderingIntent, dst [][]float32, clutWork *[8][]float64) ([][]float32, bool) {
	n := len(xyzX)
	p.applyAbsIntentDst(intent, xyzX, xyzY, xyzZ)
	lut := pickICCLUT(p.b2a, intent)
	if (intent == IntentRelative || intent == IntentAbsolute) && p.b2a[1] == nil && p.mtrc != nil {
		lut = nil
	}
	if lut != nil && lut.inCh == 3 {
		outCh := lut.outCh
		getWork := func() ([4][]float64, [4][]float64) {
			if clutWork != nil && len(clutWork[0]) >= n {
				return [4][]float64{clutWork[0][:n], clutWork[1][:n], clutWork[2][:n], clutWork[3][:n]},
					[4][]float64{clutWork[4][:n], clutWork[5][:n], clutWork[6][:n], clutWork[7][:n]}
			}
			slab := make([]float64, n*8)
			return [4][]float64{slab[:n], slab[n : n*2], slab[n*2 : n*3], slab[n*3 : n*4]},
				[4][]float64{slab[n*4 : n*5], slab[n*5 : n*6], slab[n*6 : n*7], slab[n*7 : n*8]}
		}
		if p.colorSpace == "CMYK" && outCh == 4 {
			out := allocCMSOutPlanes(dst, 4, n)
			if n > 0 && lut.canEvalBatch() {
				inBuf, outBuf := getWork()
				xyzD50BatchToICCPCS(xyzX, xyzY, xyzZ, inBuf[0], inBuf[1], inBuf[2], lut.pcs, lut.kind)
				lut.evalBatch(inBuf, outBuf, n)
				for c := range 4 {
					src := outBuf[c]
					dstC := out[c]
					for i := range n {
						dstC[i] = float32(1.0 - clamp01(src[i]))
					}
				}
			} else {
				for i := range n {
					in := xyzD50ToICCPCS(xyzX[i], xyzY[i], xyzZ[i], lut.pcs, lut.kind)
					res := lut.eval(in)
					for c := range 4 {
						out[c][i] = float32(1.0 - clamp01(res[c]))
					}
				}
			}
			return out, true
		}
		if (p.colorSpace == "GRAY" && outCh == 1) || (p.colorSpace == "RGB " && outCh == 3) {
			out := allocCMSOutPlanes(dst, outCh, n)
			if n > 0 && outCh == 3 && lut.canEvalBatch() {
				inBuf, outBuf := getWork()
				xyzD50BatchToICCPCS(xyzX, xyzY, xyzZ, inBuf[0], inBuf[1], inBuf[2], lut.pcs, lut.kind)
				lut.evalBatch(inBuf, outBuf, n)
				for c := range 3 {
					src := outBuf[c]
					dstC := out[c]
					for i := range n {
						dstC[i] = float32(src[i])
					}
				}
			} else {
				for i := range n {
					in := xyzD50ToICCPCS(xyzX[i], xyzY[i], xyzZ[i], lut.pcs, lut.kind)
					res := lut.eval(in)
					for c := range outCh {
						out[c][i] = float32(res[c])
					}
				}
			}
			return out, true
		}
	}
	if p.mtrc == nil {
		return nil, false
	}
	if p.mtrc.isGray {
		out := allocCMSOutPlanes(dst, 1, n)
		g := out[0]
		for i := range n {
			g[i] = float32(p.mtrc.trc[0].fromLinear(xyzY[i]))
		}
		return out, true
	}
	if !p.hasXYZToRGB {
		return nil, false
	}
	out := allocCMSOutPlanes(dst, 3, n)
	if n > 0 {
		ma := mat3F64Args{x: &xyzX[0], y: &xyzY[0], z: &xyzZ[0], n: int64(n), mat: [9]float64(p.xyzD50ToRGB)}
		mat3F64InPlaceSIMD(&ma)
		applyICCCurveFromLinearF64ToF32(&p.mtrc.trc[0], xyzX, out[0])
		applyICCCurveFromLinearF64ToF32(&p.mtrc.trc[1], xyzY, out[1])
		applyICCCurveFromLinearF64ToF32(&p.mtrc.trc[2], xyzZ, out[2])
	}
	return out, true
}

// mediaWhiteXYZ 读取绝对色度意图回退所需的媒体白点XYZ坐标
// 返回: [3]float64 媒体白点CIE XYZ坐标, bool 是否存在有效媒体白点
func (p *iccProfileParsed) mediaWhiteXYZ() ([3]float64, bool) {
	if !p.hasWtpt || p.wtpt[0] <= 1e-6 || p.wtpt[1] <= 1e-6 || p.wtpt[2] <= 1e-6 {
		return [3]float64{}, false
	}
	return p.wtpt, true
}

// applyAbsIntentSrc 在绝对色度渲染意图下按ICC.1:2022 Annex D.3.2将D50相对XYZ转换为绝对色度XYZ
// 入参: intent 渲染意图, xyzX X分量切片, xyzY Y分量切片, xyzZ Z分量切片
func (p *iccProfileParsed) applyAbsIntentSrc(intent RenderingIntent, xyzX, xyzY, xyzZ []float64) {
	if intent != IntentAbsolute {
		return
	}
	if p.version >= 4 && (p.profileClass == "mntr" || p.profileClass == "spac" || p.profileClass == "scnr" || p.profileClass == "prtr") && p.hasChad {
		if invChad, ok := mat3Inv(p.chad); ok {
			sx, sy, sz := 1.0, 1.0, 1.0
			if p.profileClass != "mntr" {
				if mw, hasMW := p.mediaWhiteXYZ(); hasMW {
					sx = mw[0] / iccD50WhiteXYZ[0]
					sy = mw[1] / iccD50WhiteXYZ[1]
					sz = mw[2] / iccD50WhiteXYZ[2]
				}
			}
			for i := range xyzX {
				x, y, z := mat3Vec(invChad, xyzX[i]*sx, xyzY[i]*sy, xyzZ[i]*sz)
				xyzX[i], xyzY[i], xyzZ[i] = x, y, z
			}
			return
		}
	}
	mw, ok := p.mediaWhiteXYZ()
	if !ok {
		return
	}
	sx := mw[0] / iccD50WhiteXYZ[0]
	sy := mw[1] / iccD50WhiteXYZ[1]
	sz := mw[2] / iccD50WhiteXYZ[2]
	for i := range xyzX {
		xyzX[i] *= sx
		xyzY[i] *= sy
		xyzZ[i] *= sz
	}
}

// applyAbsIntentDst 在绝对色度渲染意图下按ICC.1:2022 Annex D.3.2将绝对XYZ逆转换回D50相对XYZ
// 入参: intent 渲染意图, xyzX X分量切片, xyzY Y分量切片, xyzZ Z分量切片
func (p *iccProfileParsed) applyAbsIntentDst(intent RenderingIntent, xyzX, xyzY, xyzZ []float64) {
	if intent != IntentAbsolute {
		return
	}
	if p.version >= 4 && (p.profileClass == "mntr" || p.profileClass == "spac" || p.profileClass == "scnr" || p.profileClass == "prtr") && p.hasChad {
		if _, ok := mat3Inv(p.chad); ok {
			sx, sy, sz := 1.0, 1.0, 1.0
			if p.profileClass != "mntr" {
				if mw, hasMW := p.mediaWhiteXYZ(); hasMW {
					sx = iccD50WhiteXYZ[0] / mw[0]
					sy = iccD50WhiteXYZ[1] / mw[1]
					sz = iccD50WhiteXYZ[2] / mw[2]
				}
			}
			for i := range xyzX {
				x, y, z := mat3Vec(p.chad, xyzX[i], xyzY[i], xyzZ[i])
				xyzX[i], xyzY[i], xyzZ[i] = x*sx, y*sy, z*sz
			}
			return
		}
	}
	mw, ok := p.mediaWhiteXYZ()
	if !ok {
		return
	}
	sx := iccD50WhiteXYZ[0] / mw[0]
	sy := iccD50WhiteXYZ[1] / mw[1]
	sz := iccD50WhiteXYZ[2] / mw[2]
	for i := range xyzX {
		xyzX[i] *= sx
		xyzY[i] *= sy
		xyzZ[i] *= sz
	}
}

// readChunk 将[p0,p0+cnt)区间的源通道像素读取到dst单精度缓冲（浮点直接拷贝、整数按位深即时转换）
// 入参: dst 目标单精度缓冲切片, p0 起始像素索引, cnt 像素数量
func (s displayBandSource) readChunk(dst []float32, p0, cnt int) {
	if s.fp != nil {
		copy(dst[:cnt], s.fp[p0:p0+cnt])
		return
	}
	convertModularIntRangeToFloat(dst[:cnt], s.ip[p0:p0+cnt], s.bd)
}

// allocDisplayTargetImage 按目标色彩空间、色深与Alpha关联状态分配最终标准库image.Image及其像素切片
// 入参: w 图像宽度, h 图像高度, dstGray 目标是否为灰度空间, highDepth 是否输出16位高色深, outPremul 是否输出预乘Alpha, hasAlpha 是否含Alpha通道
// 返回: image.Image 目标标准库图像, []byte 像素字节切片, int 每像素字节数
func allocDisplayTargetImage(w, h int, dstGray, highDepth, outPremul, hasAlpha bool) (image.Image, []byte, int) {
	rect := image.Rect(0, 0, w, h)
	if dstGray && !hasAlpha {
		if highDepth {
			gi := image.NewGray16(rect)
			return gi, gi.Pix, 2
		}
		gi := image.NewGray(rect)
		return gi, gi.Pix, 1
	}
	if highDepth {
		if outPremul && hasAlpha {
			ri := image.NewRGBA64(rect)
			return ri, ri.Pix, 8
		}
		ni := image.NewNRGBA64(rect)
		return ni, ni.Pix, 8
	}
	if outPremul && hasAlpha {
		ri := image.NewRGBA(rect)
		return ri, ri.Pix, 4
	}
	ni := image.NewNRGBA(rect)
	return ni, ni.Pix, 4
}

// packDisplayBandChunk 在单个条带子块内执行可选重预乘并通过SIMD将单精度结果直接打包写入目标像素缓冲
// 入参: outR 红色或灰度输出缓冲, outG 绿色输出缓冲（灰度时可为nil）, outB 蓝色输出缓冲（灰度时可为nil）, aSub 可选Alpha子块切片, dstPix 目标像素字节区间, cnt 像素数, dstGray 目标是否为灰度, highDepth 是否16位输出, outPremul 是否输出预乘Alpha
func packDisplayBandChunk(outR, outG, outB, aSub []float32, dstPix []byte, cnt int, dstGray, highDepth, outPremul bool) {
	if cnt <= 0 {
		return
	}
	var aPtr *float32
	if aSub != nil {
		aPtr = &aSub[0]
	}
	if dstGray {
		if outPremul && aSub != nil {
			for i := range cnt {
				outR[i] *= aSub[i]
			}
		}
		if aSub == nil {
			if highDepth {
				for i := range cnt {
					v := floatToUint16(outR[i])
					dstPix[i*2] = byte(v >> 8)
					dstPix[i*2+1] = byte(v)
				}
				return
			}
			pa := packFloat32RowArgs{r: &outR[0], dst: &dstPix[0], n: int64(cnt)}
			packFloat32ToGray8SIMD(&pa)
			return
		}
		if highDepth {
			var pm int64
			if outPremul {
				pm = 1
			}
			pa := packFloat32RowArgs{r: &outR[0], g: &outR[0], b: &outR[0], a: aPtr, dst: &dstPix[0], n: int64(cnt), premul: pm}
			packFloat32ToNRGBA64SIMD(&pa)
			return
		}
		if outPremul {
			pa := packFloat32RowArgs{r: &outR[0], g: &outR[0], b: &outR[0], a: aPtr, dst: &dstPix[0], n: int64(cnt), premul: 1}
			packFloat32ToRGBA8SIMD(&pa)
			return
		}
		pa := packFloat32RowArgs{r: &outR[0], g: &outR[0], b: &outR[0], a: aPtr, dst: &dstPix[0], n: int64(cnt)}
		packFloat32ToNRGBA8SIMD(&pa)
		return
	}
	if outPremul && aSub != nil {
		for i := range cnt {
			a := aSub[i]
			outR[i] *= a
			outG[i] *= a
			outB[i] *= a
		}
	}
	if highDepth {
		var pm int64
		if outPremul && aPtr != nil {
			pm = 1
		}
		pa := packFloat32RowArgs{r: &outR[0], g: &outG[0], b: &outB[0], a: aPtr, dst: &dstPix[0], n: int64(cnt), premul: pm}
		packFloat32ToNRGBA64SIMD(&pa)
		return
	}
	if outPremul && aPtr != nil {
		pa := packFloat32RowArgs{r: &outR[0], g: &outG[0], b: &outB[0], a: aPtr, dst: &dstPix[0], n: int64(cnt), premul: 1}
		packFloat32ToRGBA8SIMD(&pa)
		return
	}
	pa := packFloat32RowArgs{r: &outR[0], g: &outG[0], b: &outB[0], a: aPtr, dst: &dstPix[0], n: int64(cnt)}
	packFloat32ToNRGBA8SIMD(&pa)
}

// displayBanded 按64行分块行带并发执行内置CMS色彩转换并直接SIMD打包输出至image.Image，消除整图中间浮点平面分配
// 入参: ctx 用于取消控制的上下文, w 图像宽度, h 图像高度, srcs 源色彩通道视图切片（CMYK含4通道）, numColor 源主色通道数, hasAlpha 是否含Alpha通道, aSrc Alpha通道视图, unpremulBefore 变换前是否需解预乘, outPremul 输出是否需预乘, highDepth 是否16位输出, srcCE 源色彩编码, srcProf 已解析源ICC配置, dstCE 目标色彩编码, dstProf 已解析目标ICC配置, srcNits 源峰值亮度, dstNits 目标峰值亮度, oim XYB Opsin逆矩阵
// 返回: image.Image 渲染后的标准库图像, bool 是否成功执行行带直出, error 取消错误
func (b builtinCMS) displayBanded(
	ctx context.Context,
	w, h int,
	srcs []displayBandSource,
	numColor int,
	hasAlpha bool,
	aSrc displayBandSource,
	unpremulBefore, outPremul, highDepth bool,
	srcCE ColorEncoding,
	srcProf *iccProfileParsed,
	dstCE ColorEncoding,
	dstProf *iccProfileParsed,
	srcNits, dstNits float32,
	oim OpsinInverseMatrix,
) (image.Image, bool, error) {
	if err := ctx.Err(); err != nil {
		return nil, false, err
	}
	n := w * h
	if n <= 0 || (numColor != 1 && numColor != 3 && numColor != 4) || len(srcs) < numColor {
		return nil, false, nil
	}
	isCMYKInput := (srcProf != nil && srcProf.colorSpace == "CMYK") || (srcProf == nil && dstProf != nil && dstProf.isDeviceLink && dstProf.colorSpace == "CMYK")
	if isCMYKInput {
		if (numColor != 3 && numColor != 4) || len(srcs) < 4 {
			return nil, false, nil
		}
	} else if numColor == 4 {
		return nil, false, nil
	}
	resolveDefaultNits := func(prof *iccProfileParsed, ce ColorEncoding) float32 {
		if prof != nil && prof.hasCICP {
			switch prof.cicpCE.TransferFunction {
			case TransferHLG:
				return 1000.0
			case TransferPQ:
				return 10000.0
			}
			return 255.0
		}
		if isHDRTransfer(ce) {
			if ce.TransferFunction == TransferPQ {
				return 10000.0
			}
			return 1000.0
		}
		return 255.0
	}
	if srcNits <= 0 {
		srcNits = resolveDefaultNits(srcProf, srcCE)
	}
	if dstNits <= 0 {
		dstNits = resolveDefaultNits(dstProf, dstCE)
	}
	intent := dstCE.RenderingIntent
	if dstProf != nil && dstCE == (ColorEncoding{}) {
		intent = dstProf.intent
	}
	const (
		bandRows = 64
		chunkPix = 4096
	)
	numBands := (h + bandRows - 1) / bandRows
	nw := resolveWorkers(0, numBands)
	var linkProf *iccProfileParsed
	if srcProf != nil && srcProf.isDeviceLink {
		if dstProf != nil {
			return nil, false, nil
		}
		linkProf = srcProf
	} else if dstProf != nil && dstProf.isDeviceLink {
		if srcProf != nil {
			if srcProf.colorSpace != dstProf.colorSpace {
				return nil, false, nil
			}
		} else {
			switch dstProf.colorSpace {
			case "CMYK":
				if len(srcs) < 4 {
					return nil, false, nil
				}
			case "GRAY":
				if srcCE.ColorSpace != ColorSpaceGray && numColor != 1 {
					return nil, false, nil
				}
			case "RGB ":
				if srcCE.ColorSpace == ColorSpaceGray {
					return nil, false, nil
				}
			default:
				return nil, false, nil
			}
		}
		linkProf = dstProf
	}
	if linkProf != nil {
		lut := pickICCLUT(linkProf.a2b, intent)
		if lut == nil || (lut.outCh != 1 && lut.outCh != 3) {
			return nil, false, nil
		}
		switch linkProf.colorSpace {
		case "CMYK":
			if len(srcs) < 4 || lut.inCh != 4 {
				return nil, false, nil
			}
		case "GRAY":
			if lut.inCh != 1 || numColor != 1 {
				return nil, false, nil
			}
		case "RGB ":
			if lut.inCh != 3 || (numColor != 1 && numColor != 3) {
				return nil, false, nil
			}
		default:
			return nil, false, nil
		}
		switch linkProf.dstSpace {
		case "GRAY":
			if lut.outCh != 1 {
				return nil, false, nil
			}
		case "RGB ":
			if lut.outCh != 3 {
				return nil, false, nil
			}
		default:
			return nil, false, nil
		}
		checkDstCE := dstProf == nil || (dstCE != (ColorEncoding{}) && !dstCE.WantICC)
		if checkDstCE && linkProf.dstSpace == "GRAY" && dstCE.ColorSpace != ColorSpaceGray {
			return nil, false, nil
		}
		if checkDstCE && linkProf.dstSpace == "RGB " && dstCE.ColorSpace == ColorSpaceGray {
			return nil, false, nil
		}
		dstGray := lut.outCh == 1
		img, pix, bpp := allocDisplayTargetImage(w, h, dstGray, highDepth, outPremul, hasAlpha)
		canBatch := lut.canEvalBatch()
		inChCount := lut.inCh
		runBand := func(y0, y1 int, inF [4][]float32, outF [3][]float32, aBuf []float32, inD, outD *[4][]float64) {
			pStart := y0 * w
			pEnd := y1 * w
			for p0 := pStart; p0 < pEnd; p0 += chunkPix {
				cnt := min(chunkPix, pEnd-p0)
				var aSub []float32
				if hasAlpha {
					if aSrc.fp != nil {
						aSub = aSrc.fp[p0 : p0+cnt]
					} else {
						aSrc.readChunk(aBuf, p0, cnt)
						aSub = aBuf[:cnt]
					}
				}
				for c := range inChCount {
					sc := min(c, numColor-1)
					if linkProf.colorSpace == "CMYK" {
						sc = c
					}
					srcs[sc].readChunk(inF[c], p0, cnt)
					if unpremulBefore && aSub != nil {
						s := inF[c][:cnt]
						for i := range cnt {
							if a := aSub[i]; a > 1e-6 {
								s[i] /= a
							} else {
								s[i] = 0
							}
						}
					}
				}
				if canBatch {
					if linkProf.colorSpace == "CMYK" {
						for c := range 4 {
							src := inF[c][:cnt]
							dst := inD[c][:cnt]
							for i := range cnt {
								dst[i] = 1.0 - clamp01(float64(src[i]))
							}
						}
					} else {
						for c := range inChCount {
							src := inF[c][:cnt]
							dst := inD[c][:cnt]
							for i := range cnt {
								dst[i] = clamp01(float64(src[i]))
							}
						}
					}
					lut.evalBatch(*inD, *outD, cnt)
					for c := range lut.outCh {
						src := outD[c][:cnt]
						dst := outF[c][:cnt]
						for i := range cnt {
							dst[i] = float32(src[i])
						}
					}
				} else {
					for i := range cnt {
						var in [4]float64
						if linkProf.colorSpace == "CMYK" {
							for c := range 4 {
								in[c] = 1.0 - clamp01(float64(inF[c][i]))
							}
						} else {
							for c := range inChCount {
								in[c] = clamp01(float64(inF[c][i]))
							}
						}
						res := lut.eval(in)
						for c := range lut.outCh {
							outF[c][i] = float32(res[c])
						}
					}
				}
				packDisplayBandChunk(outF[0], outF[1], outF[2], aSub, pix[p0*bpp:(p0+cnt)*bpp], cnt, dstGray, highDepth, outPremul)
			}
		}
		var next atomic.Int64
		err := runWorkers(ctx, nw, nw, func(runCtx context.Context, _ int) error {
			fSlab := make([]float32, chunkPix*8)
			inF := [4][]float32{fSlab[:chunkPix], fSlab[chunkPix : chunkPix*2], fSlab[chunkPix*2 : chunkPix*3], fSlab[chunkPix*3 : chunkPix*4]}
			outF := [3][]float32{fSlab[chunkPix*4 : chunkPix*5], fSlab[chunkPix*5 : chunkPix*6], fSlab[chunkPix*6 : chunkPix*7]}
			aBuf := fSlab[chunkPix*7 : chunkPix*8]
			var inD, outD [4][]float64
			if canBatch {
				dSlab := make([]float64, chunkPix*8)
				for c := range 4 {
					inD[c] = dSlab[c*chunkPix : (c+1)*chunkPix]
					outD[c] = dSlab[(c+4)*chunkPix : (c+5)*chunkPix]
				}
			}
			for {
				if err := runCtx.Err(); err != nil {
					return err
				}
				bi := int(next.Add(1) - 1)
				if bi >= numBands {
					return nil
				}
				y0 := bi * bandRows
				runBand(y0, min(y0+bandRows, h), inF, outF, aBuf, &inD, &outD)
			}
		})
		if err != nil {
			return nil, false, err
		}
		return img, true, nil
	}
	isAbsNits := func(prof *iccProfileParsed, ce ColorEncoding) bool {
		if prof != nil && prof.hasCICP {
			return isHDRTransfer(prof.cicpCE)
		}
		return isHDRTransfer(ce) || (!ce.WantICC && ce.ColorSpace == ColorSpaceXYB)
	}
	scaleNits := 1.0
	if srcNits != dstNits && (isAbsNits(srcProf, srcCE) || isAbsNits(dstProf, dstCE)) {
		scaleNits = float64(srcNits) / float64(dstNits)
	}
	useBPC := b.bpc && intent != IntentAbsolute && (srcProf != nil || dstProf != nil)
	srcBP := 0.0
	dstBP := 0.0
	if useBPC {
		if srcProf != nil {
			srcBP = srcProf.blackPointYForDir(intent, false)
		}
		if dstProf != nil {
			dstBP = dstProf.blackPointYForDir(intent, true)
		}
	}
	inChCount := numColor
	if isCMYKInput && inChCount < 4 {
		inChCount = 4
	}
	needTmp := srcProf == nil || srcProf.hasCICP
	needCLUTWork := (srcProf != nil && pickICCLUT(srcProf.a2b, intent) != nil) || (dstProf != nil && pickICCLUT(dstProf.b2a, intent) != nil)
	var srcMatCache *mat3
	var dstMatCache *mat3
	probeCnt := min(n, 64)
	probeF := make([]float32, probeCnt*(inChCount+3))
	probeIn := make([][]float32, inChCount)
	for c := range inChCount {
		probeIn[c] = probeF[c*probeCnt : (c+1)*probeCnt]
		srcs[c].readChunk(probeIn[c], 0, probeCnt)
	}
	var probeTmp [3][]float32
	if needTmp {
		for c := range 3 {
			probeTmp[c] = probeF[(inChCount+c)*probeCnt : (inChCount+c+1)*probeCnt]
		}
	}
	probeXYZ := make([]float64, probeCnt*3)
	px0, py0, pz0 := probeXYZ[:probeCnt], probeXYZ[probeCnt:probeCnt*2], probeXYZ[probeCnt*2:probeCnt*3]
	if srcProf != nil {
		if !srcProf.toXYZD50WithNitsBuf(probeIn, numColor, intent, srcNits, px0, py0, pz0, &probeTmp, &srcMatCache, nil) {
			return nil, false, nil
		}
	} else {
		if !enumPlanesToXYZD50Buf(srcCE, probeIn, numColor, intent, srcNits, oim, px0, py0, pz0, &probeTmp, &srcMatCache) {
			return nil, false, nil
		}
	}
	var probeOut [][]float32
	var ok bool
	if dstProf != nil {
		probeOut, ok = dstProf.fromXYZD50WithNitsBuf(px0, py0, pz0, intent, dstNits, nil, &dstMatCache, nil)
	} else {
		probeOut, ok = enumPlanesFromXYZD50Buf(dstCE, intent, dstNits, oim, px0, py0, pz0, nil, &dstMatCache)
	}
	if !ok || (len(probeOut) != 1 && len(probeOut) != 3) {
		return nil, false, nil
	}
	outCh := len(probeOut)
	dstGray := outCh == 1
	img, pix, bpp := allocDisplayTargetImage(w, h, dstGray, highDepth, outPremul, hasAlpha)
	allocWorker := func() ([]float64, []float64, []float64, [3][]float32, *[8][]float64, [][]float32, [][]float32, []float32) {
		xyzSlab := make([]float64, chunkPix*3)
		var tb [3][]float32
		if needTmp {
			tSlab := make([]float32, chunkPix*3)
			tb[0], tb[1], tb[2] = tSlab[:chunkPix], tSlab[chunkPix:chunkPix*2], tSlab[chunkPix*2:chunkPix*3]
		}
		var cw *[8][]float64
		if needCLUTWork {
			cSlab := make([]float64, chunkPix*8)
			var cwArr [8][]float64
			for c := range 8 {
				cwArr[c] = cSlab[c*chunkPix : (c+1)*chunkPix]
			}
			cw = &cwArr
		}
		ioSlab := make([]float32, chunkPix*(inChCount+outCh+1))
		wIn := make([][]float32, inChCount)
		for c := range inChCount {
			wIn[c] = ioSlab[c*chunkPix : (c+1)*chunkPix]
		}
		wOut := make([][]float32, outCh)
		for c := range outCh {
			wOut[c] = ioSlab[(inChCount+c)*chunkPix : (inChCount+c+1)*chunkPix]
		}
		aBuf := ioSlab[(inChCount+outCh)*chunkPix:]
		return xyzSlab[:chunkPix], xyzSlab[chunkPix : chunkPix*2], xyzSlab[chunkPix*2 : chunkPix*3], tb, cw, wIn, wOut, aBuf
	}
	var next atomic.Int64
	err := runWorkers(ctx, nw, nw, func(runCtx context.Context, _ int) error {
		wx, wy, wz, wt, wc, wIn, wOut, aBuf := allocWorker()
		inView := make([][]float32, inChCount)
		outView := make([][]float32, outCh)
		for {
			if err := runCtx.Err(); err != nil {
				return err
			}
			bi := int(next.Add(1) - 1)
			if bi >= numBands {
				return nil
			}
			y0 := bi * bandRows
			y1 := min(y0+bandRows, h)
			pStart := y0 * w
			pEnd := y1 * w
			for p0 := pStart; p0 < pEnd; p0 += chunkPix {
				cnt := min(chunkPix, pEnd-p0)
				var aSub []float32
				if hasAlpha {
					if aSrc.fp != nil {
						aSub = aSrc.fp[p0 : p0+cnt]
					} else {
						aSrc.readChunk(aBuf, p0, cnt)
						aSub = aBuf[:cnt]
					}
				}
				for c := range inChCount {
					if !unpremulBefore && srcs[c].fp != nil {
						inView[c] = srcs[c].fp[p0 : p0+cnt]
					} else {
						srcs[c].readChunk(wIn[c], p0, cnt)
						if unpremulBefore && aSub != nil {
							s := wIn[c][:cnt]
							for i := range cnt {
								if a := aSub[i]; a > 1e-6 {
									s[i] /= a
								} else {
									s[i] = 0
								}
							}
						}
						inView[c] = wIn[c][:cnt]
					}
				}
				cx, cy, cz := wx[:cnt], wy[:cnt], wz[:cnt]
				smPtr, dmPtr := srcMatCache, dstMatCache
				if srcProf != nil {
					if !srcProf.toXYZD50WithNitsBuf(inView, numColor, intent, srcNits, cx, cy, cz, &wt, &smPtr, wc) {
						return errCMSChunkUnsupported
					}
				} else {
					if !enumPlanesToXYZD50Buf(srcCE, inView, numColor, intent, srcNits, oim, cx, cy, cz, &wt, &smPtr) {
						return errCMSChunkUnsupported
					}
				}
				if scaleNits != 1.0 {
					if useBPC && srcBP > 0 {
						applyBPCXYZD50(cx, cy, cz, srcBP, 0)
					}
					for i := range cnt {
						cx[i] *= scaleNits
						cy[i] *= scaleNits
						cz[i] *= scaleNits
					}
					if useBPC && dstBP > 0 {
						applyBPCXYZD50(cx, cy, cz, 0, dstBP)
					}
				} else if useBPC {
					applyBPCXYZD50(cx, cy, cz, srcBP, dstBP)
				}
				for c := range outCh {
					outView[c] = wOut[c][:cnt]
				}
				var chunkOut [][]float32
				var cok bool
				if dstProf != nil {
					chunkOut, cok = dstProf.fromXYZD50WithNitsBuf(cx, cy, cz, intent, dstNits, outView, &dmPtr, wc)
				} else {
					chunkOut, cok = enumPlanesFromXYZD50Buf(dstCE, intent, dstNits, oim, cx, cy, cz, outView, &dmPtr)
				}
				if !cok || len(chunkOut) != outCh {
					return errCMSChunkUnsupported
				}
				var outG, outB []float32
				if outCh == 3 {
					outG, outB = chunkOut[1], chunkOut[2]
				}
				packDisplayBandChunk(chunkOut[0], outG, outB, aSub, pix[p0*bpp:(p0+cnt)*bpp], cnt, dstGray, highDepth, outPremul)
			}
		}
	})
	if err != nil {
		if errors.Is(err, errCMSChunkUnsupported) {
			return nil, false, nil
		}
		return nil, false, err
	}
	return img, true, nil
}

// displayRasterBanded 将Raster经内置ICC、Matrix-TRC或广色域与HDR管线按64行分块行带直写输出至image.Image，消除整图中间浮点平面分配
// 入参: ctx 用于取消控制的上下文, r 源光栅图像, dstCE 目标枚举色彩编码（可为nil）, o 显示选项
// 返回: image.Image 渲染后的标准库图像, bool 是否命中行带直出快路径, error 取消、格式或配置错误
func displayRasterBanded(ctx context.Context, r *Raster, dstCE *ColorEncoding, o DisplayOptions) (image.Image, bool, error) {
	if err := ctx.Err(); err != nil {
		return nil, false, err
	}
	w, h := r.Width, r.Height
	nPix := w * h
	numColor := r.ColorChannels
	baseBD := r.BitDepth
	if baseBD.BitsPerSample == 0 {
		baseBD.BitsPerSample = 8
	}
	getChSource := func(ch int, bd BitDepth) (displayBandSource, bool) {
		if ch < len(r.Planes) && len(r.Planes[ch]) >= nPix {
			return displayBandSource{fp: r.Planes[ch]}, true
		}
		if ch < len(r.IntPlanes) && len(r.IntPlanes[ch]) >= nPix {
			return displayBandSource{ip: r.IntPlanes[ch], bd: bd}, true
		}
		return displayBandSource{}, false
	}
	colorSrcs := make([]displayBandSource, numColor)
	for c := range numColor {
		s, ok := getChSource(c, baseBD)
		if !ok {
			return nil, false, nil
		}
		colorSrcs[c] = s
	}
	srcCE := r.ColorEncoding
	srcICC := r.ICCProfile
	targetCE := srcCE
	var outICC []byte
	if len(o.OutputICCProfile) > 0 {
		targetCE = defaultColorEncoding(false)
		if iccOutputColorSpace(o.OutputICCProfile) == "GRAY" {
			targetCE = defaultColorEncoding(true)
		}
		if dstCE != nil {
			targetCE.RenderingIntent = dstCE.RenderingIntent
		}
		targetCE.WantICC = true
		outICC = o.OutputICCProfile
	} else if dstCE != nil {
		targetCE = *dstCE
		targetCE.WantICC = false
	} else {
		outICC = srcICC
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
	if targetCE.ColorSpace == ColorSpaceXYB || iccOutputColorSpace(outICC) == "CMYK" {
		return nil, false, nil
	}
	alphaIdx := r.AlphaIndex()
	blackIdx := r.BlackIndex()
	var aSrc displayBandSource
	hasAlpha := false
	srcPremul := false
	if alphaIdx >= 0 {
		aBD := r.ExtraChannels[alphaIdx].BitDepth
		if aBD.BitsPerSample == 0 {
			aBD = baseBD
		}
		if s, ok := getChSource(numColor+alphaIdx, aBD); ok {
			aSrc = s
			hasAlpha = true
			srcPremul = r.ExtraChannels[alphaIdx].AlphaAssociated
		}
	}
	highDepth := r.BitDepth.FloatSample || r.BitDepth.BitsPerSample > 8
	if alphaIdx >= 0 && (r.ExtraChannels[alphaIdx].BitDepth.FloatSample || r.ExtraChannels[alphaIdx].BitDepth.BitsPerSample > 8) {
		highDepth = true
	}
	unpremulBefore := srcPremul
	outPremul := srcPremul && !o.UnpremultiplyAlpha
	oim := r.OpsinInverseMatrix
	if oim == (OpsinInverseMatrix{}) {
		oim = defaultOpsinInverseMatrix
	}
	var srcMTRC *iccMatrixTRC
	var srcProf *iccProfileParsed
	if srcCE.WantICC && len(srcICC) > 0 {
		if parseICCCICPOnly(srcICC, srcCE.RenderingIntent) == nil {
			srcMTRC = parseICCMatrixTRC(srcICC)
		}
		if srcMTRC == nil {
			var err error
			srcProf, err = parseICCProfileWithOptions(ctx, srcICC, iccLoadA2B)
			if err != nil {
				return nil, false, err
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
			dstProf, err = parseICCProfileWithOptions(ctx, outICC, iccDestLoadMask(outICC))
			if err != nil {
				return nil, false, err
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
	srcNits := float64(r.ToneMapping.IntensityTarget)
	if srcNits <= 0 {
		if srcIsPQ {
			srcNits = 10000.0
		} else if srcIsHLG {
			srcNits = 1000.0
		} else {
			srcNits = 255.0
		}
	}
	outNits := float64(o.DisplayNits)
	keepSrcICC := dstCE == nil && len(o.OutputICCProfile) == 0 && srcCE.WantICC
	if outNits <= 0 {
		if keepSrcICC {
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
	needToneMap := (srcNits > outNits && !srcIsHLG) || (outNits > srcNits && (dstIsPQ || dstIsHLG)) || (!isHDRTransfer(dstEffCE) && (srcIsPQ || srcIsHLG)) || (srcIsHLG && dstIsHLG && srcNits != outNits)
	srcNeedCLUT := srcCE.WantICC && len(srcICC) > 0 && srcMTRC == nil
	dstNeedCLUT := len(outICC) > 0 && dstMTRC == nil
	needAbsCMS := targetCE.RenderingIntent == IntentAbsolute && (len(outICC) > 0 || len(srcICC) > 0)
	useCMS := (dstCE != nil || len(o.OutputICCProfile) > 0 || needToneMap) && (srcNeedCLUT || dstNeedCLUT || needAbsCMS)
	if useCMS && !needToneMap && (dstCE != nil || len(o.OutputICCProfile) > 0) {
		cmsSrcs := colorSrcs
		cmsInputICC := srcICC
		if len(cmsInputICC) == 0 && len(outICC) >= 24 && string(outICC[12:16]) == "link" {
			cmsInputICC = outICC
		}
		if blackIdx >= 0 && numColor == 3 && len(cmsInputICC) >= 20 && string(cmsInputICC[16:20]) == "CMYK" {
			kBD := r.ExtraChannels[blackIdx].BitDepth
			if kBD.BitsPerSample == 0 {
				kBD = baseBD
			}
			ks, ok := getChSource(numColor+blackIdx, kBD)
			if !ok {
				return nil, false, nil
			}
			cmsSrcs = []displayBandSource{colorSrcs[0], colorSrcs[1], colorSrcs[2], ks}
		} else if blackIdx >= 0 {
			return nil, false, nil
		}
		cmsSrcProf := srcProf
		if len(srcICC) > 0 && cmsSrcProf == nil {
			var err error
			cmsSrcProf, err = parseICCProfileWithOptions(ctx, srcICC, iccLoadA2B)
			if err != nil {
				return nil, false, err
			}
		}
		cmsDstProf := dstProf
		if len(outICC) > 0 && cmsDstProf == nil {
			var err error
			cmsDstProf, err = parseICCProfileWithOptions(ctx, outICC, iccDestLoadMask(outICC))
			if err != nil {
				return nil, false, err
			}
		}
		if (len(srcICC) == 0 || cmsSrcProf != nil) && (len(outICC) == 0 || cmsDstProf != nil) {
			img, ok, err := builtinCMS{}.displayBanded(ctx, w, h, cmsSrcs, numColor, hasAlpha, aSrc, unpremulBefore, outPremul, highDepth, srcCE, cmsSrcProf, targetCE, cmsDstProf, float32(srcNits), float32(outNits), oim)
			if err != nil || ok {
				return img, ok, err
			}
		}
	}
	if blackIdx >= 0 || useCMS || (srcIsPQ && !isHDRTransfer(dstEffCE) && srcNits <= outNits) {
		return nil, false, nil
	}
	srcIsXYB := srcCE.ColorSpace == ColorSpaceXYB
	srcWorkCE := srcCE
	var baseXYB xybRowArgs
	if srcIsXYB {
		baseXYB = prepareXYBRowArgs(oim, float32(srcNits))
		srcWorkCE = defaultColorEncoding(false)
	}
	srcWideGamutICC := false
	if !srcIsXYB && srcCE.WantICC && srcMTRC != nil {
		if !srcMTRC.isGray && numColor != 1 {
			id := mat3{1, 0, 0, 0, 1, 0, 0, 0, 1}
			for k := range 9 {
				if math.Abs(srcMTRC.iccToSRGB[k]-id[k]) > 1e-3 {
					srcWideGamutICC = true
					break
				}
			}
		}
		srcWorkCE.WantICC = false
		srcWorkCE.Primaries = PrimariesSRGB
		srcWorkCE.WhitePoint = WhitePointD65
	}
	srcHLGScene := !srcIsXYB && !srcCE.WantICC && srcIsHLG && (dstIsHLG || !isHDRTransfer(dstEffCE))
	srcHLGApplied := srcHLGScene && !dstIsHLG
	if srcHLGApplied {
		srcHLGScene = false
	}
	var srcToSRGBMat mat3
	needSrcMat := false
	if !srcWorkCE.WantICC && (numColor == 3 || (numColor == 1 && targetCE.RenderingIntent == IntentAbsolute && srcWorkCE.WhitePoint != 0 && srcWorkCE.WhitePoint != WhitePointD65)) {
		srcForMat := srcWorkCE
		srcForMat.RenderingIntent = targetCE.RenderingIntent
		if numColor == 1 {
			srcForMat.ColorSpace = ColorSpaceRGB
			srcForMat.Primaries = PrimariesSRGB
		}
		if m, need := linearSRGBToTargetMatrix(srcForMat); need {
			if invM, ok := mat3Inv(m); ok {
				srcToSRGBMat = invM
				needSrcMat = true
			}
		}
	}
	dstGray := targetCE.ColorSpace == ColorSpaceGray
	if !targetCE.WantICC {
		dstMTRC = nil
	}
	tmCE := defaultColorEncoding(false)
	var dstMat mat3
	needDstMat := false
	needGamutMap := false
	if !dstGray {
		if targetCE.WantICC {
			if dstMTRC != nil && !dstMTRC.isGray {
				if invM, ok := mat3Inv(dstMTRC.iccToSRGB); ok {
					dstMat = invM
					needDstMat = true
				}
			}
		} else {
			tmCE = targetCE
			if m, need := linearSRGBToTargetMatrix(targetCE); need {
				dstMat = m
				needDstMat = true
			}
			if (srcWideGamutICC && targetCE.Primaries == PrimariesSRGB) || (!srcWorkCE.WantICC && srcWorkCE.Primaries != targetCE.Primaries && (targetCE.Primaries == PrimariesSRGB || (srcWorkCE.Primaries == PrimariesBT2100 && targetCE.Primaries == PrimariesP3))) {
				needGamutMap = true
			}
		}
	}
	img, pix, bpp := allocDisplayTargetImage(w, h, dstGray, highDepth, outPremul, hasAlpha)
	const (
		bandRows = 64
		chunkPix = 4096
	)
	numBands := (h + bandRows - 1) / bandRows
	nw := resolveWorkers(0, numBands)
	srcMTRCSRGB := !srcIsXYB && srcCE.WantICC && srcMTRC != nil && !srcMTRC.isGray && numColor != 1 &&
		isSRGBParametricCurve(&srcMTRC.trc[0]) && isSRGBParametricCurve(&srcMTRC.trc[1]) && isSRGBParametricCurve(&srcMTRC.trc[2])
	needF64 := !srcIsXYB && srcCE.WantICC && srcMTRC != nil && !srcMTRC.isGray && numColor != 1 && !srcMTRCSRGB
	var next atomic.Int64
	err := runWorkers(ctx, nw, nw, func(runCtx context.Context, _ int) error {
		fSlab := make([]float32, chunkPix*4)
		rBuf := fSlab[:chunkPix]
		gBuf := fSlab[chunkPix : chunkPix*2]
		bBuf := fSlab[chunkPix*2 : chunkPix*3]
		aBuf := fSlab[chunkPix*3 : chunkPix*4]
		var f64X, f64Y, f64Z []float64
		if needF64 {
			dSlab := make([]float64, chunkPix*3)
			f64X, f64Y, f64Z = dSlab[:chunkPix], dSlab[chunkPix:chunkPix*2], dSlab[chunkPix*2:chunkPix*3]
		}
		for {
			if err := runCtx.Err(); err != nil {
				return err
			}
			bi := int(next.Add(1) - 1)
			if bi >= numBands {
				return nil
			}
			y0 := bi * bandRows
			y1 := min(y0+bandRows, h)
			pStart := y0 * w
			pEnd := y1 * w
			for p0 := pStart; p0 < pEnd; p0 += chunkPix {
				cnt := min(chunkPix, pEnd-p0)
				rb, gb, bb := rBuf[:cnt], gBuf[:cnt], bBuf[:cnt]
				var aSub []float32
				if hasAlpha {
					if aSrc.fp != nil {
						aSub = aSrc.fp[p0 : p0+cnt]
					} else {
						aSrc.readChunk(aBuf, p0, cnt)
						aSub = aBuf[:cnt]
					}
				}
				if numColor == 1 {
					colorSrcs[0].readChunk(rb, p0, cnt)
					if unpremulBefore && aSub != nil {
						for i := range cnt {
							if a := aSub[i]; a > 1e-6 {
								rb[i] /= a
							} else {
								rb[i] = 0
							}
						}
					}
					copy(gb, rb)
					copy(bb, rb)
				} else {
					colorSrcs[0].readChunk(rb, p0, cnt)
					colorSrcs[1].readChunk(gb, p0, cnt)
					colorSrcs[2].readChunk(bb, p0, cnt)
					if unpremulBefore && aSub != nil {
						for i := range cnt {
							if a := aSub[i]; a > 1e-6 {
								rb[i] /= a
								gb[i] /= a
								bb[i] /= a
							} else {
								rb[i], gb[i], bb[i] = 0, 0, 0
							}
						}
					}
				}
				if srcIsXYB {
					ua := scaleXYBArgs{x: &rb[0], y: &gb[0], b: &bb[0], n: int64(cnt)}
					unscaleXYBPlanesSIMD(&ua)
					xa := baseXYB
					xa.x, xa.y, xa.b, xa.n = &rb[0], &gb[0], &bb[0], int64(cnt)
					xybToLinearSRGBSIMD(&xa)
				} else if srcCE.WantICC && srcMTRC != nil {
					if srcMTRC.isGray || numColor == 1 {
						for i := range cnt {
							lv := float32(srcMTRC.trc[0].toLinear(float64(rb[i])))
							rb[i], gb[i], bb[i] = lv, lv, lv
						}
					} else if srcMTRCSRGB {
						s0 := srgbSliceArgs{plane: &rb[0], n: int64(cnt)}
						srgbEOTFSliceSIMD(&s0)
						s1 := srgbSliceArgs{plane: &gb[0], n: int64(cnt)}
						srgbEOTFSliceSIMD(&s1)
						s2 := srgbSliceArgs{plane: &bb[0], n: int64(cnt)}
						srgbEOTFSliceSIMD(&s2)
						ma := mat3RowArgs{r: &rb[0], g: &gb[0], b: &bb[0], n: int64(cnt), mat: [9]float64(srcMTRC.iccToSRGB)}
						applyMat3RowSIMD(&ma)
					} else {
						dx, dy, dz := f64X[:cnt], f64Y[:cnt], f64Z[:cnt]
						applyICCCurveToLinearF32ToF64(&srcMTRC.trc[0], rb, dx)
						applyICCCurveToLinearF32ToF64(&srcMTRC.trc[1], gb, dy)
						applyICCCurveToLinearF32ToF64(&srcMTRC.trc[2], bb, dz)
						ma := mat3F64ToF32Args{x: &dx[0], y: &dy[0], z: &dz[0], r: &rb[0], g: &gb[0], b: &bb[0], n: int64(cnt), mat: [9]float64(srcMTRC.iccToSRGB)}
						mat3F64ToF32SIMD(&ma)
					}
				} else if srcHLGScene || srcHLGApplied {
					for i := range cnt {
						rb[i] = float32(hlgChannelToScene(float64(rb[i])))
						gb[i] = float32(hlgChannelToScene(float64(gb[i])))
						bb[i] = float32(hlgChannelToScene(float64(bb[i])))
					}
					if srcHLGApplied {
						applyHLGOOTFLinear(rb, gb, bb, srcWorkCE, outNits, false)
					}
				} else {
					applyTransferEOTFWorkers(rb, gb, bb, srcCE, float32(srcNits), 1)
				}
				if needSrcMat {
					ma := mat3RowArgs{r: &rb[0], g: &gb[0], b: &bb[0], n: int64(cnt), mat: [9]float64(srcToSRGBMat)}
					applyMat3RowSIMD(&ma)
				}
				var gOut, bOut []float32
				if dstGray {
					ga := mergeLinearGrayArgs{r: &rb[0], g: &gb[0], b: &bb[0], n: int64(cnt)}
					mergeLinearGrayRowSIMD(&ga)
				} else {
					gOut, bOut = gb, bb
					if needDstMat {
						ma := mat3RowArgs{r: &rb[0], g: &gb[0], b: &bb[0], n: int64(cnt), mat: [9]float64(dstMat)}
						applyMat3RowSIMD(&ma)
					}
				}
				if srcHLGScene {
					for i := range cnt {
						rb[i] = float32(linearToHLGChannel(float64(rb[i])))
						if gOut != nil {
							gOut[i] = float32(linearToHLGChannel(float64(gOut[i])))
							bOut[i] = float32(linearToHLGChannel(float64(bOut[i])))
						}
					}
				} else {
					if srcHLGApplied {
						if gOut != nil {
							gamutMapLinear(rb, gOut, bOut, tmCE)
						} else {
							for i := range cnt {
								rb[i] = float32(clamp01(float64(rb[i])))
							}
						}
					} else if srcNits > outNits {
						applyToneMappingLinearEx(rb, gOut, bOut, tmCE, r.ToneMapping, srcNits, outNits, true)
					} else if outNits > srcNits && (dstIsPQ || dstIsHLG) {
						sc := float32(srcNits / outNits)
						for i := range cnt {
							rb[i] *= sc
							if gOut != nil {
								gOut[i] *= sc
								bOut[i] *= sc
							}
						}
					} else if needGamutMap && gOut != nil && !isHDRTransfer(targetCE) {
						gamutMapLinear(rb, gOut, bOut, tmCE)
					}
					if targetCE.WantICC {
						if dstMTRC != nil {
							if dstGray || dstMTRC.isGray {
								for i := range cnt {
									rb[i] = float32(dstMTRC.trc[0].fromLinear(float64(rb[i])))
								}
							} else {
								for i := range cnt {
									rb[i] = float32(dstMTRC.trc[0].fromLinear(float64(rb[i])))
									gb[i] = float32(dstMTRC.trc[1].fromLinear(float64(gb[i])))
									bb[i] = float32(dstMTRC.trc[2].fromLinear(float64(bb[i])))
								}
							}
						} else {
							applyTransferOETF(rb, gOut, bOut, defaultColorEncoding(dstGray), float32(outNits))
						}
					} else {
						applyTransferOETF(rb, gOut, bOut, targetCE, float32(outNits))
					}
				}
				packDisplayBandChunk(rb, gOut, bOut, aSub, pix[p0*bpp:(p0+cnt)*bpp], cnt, dstGray, highDepth, outPremul)
			}
		}
	})
	if err != nil {
		return nil, false, err
	}
	return img, true, nil
}
