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
	"encoding/binary"
	"math"
)

// iccPCSXYZ与iccPCSLab定义ICC配置文件连接空间类型
const (
	iccPCSXYZ = uint8(0)
	iccPCSLab = uint8(1)
)

// iccLUTMft1至iccLUTMBA定义ICC查找表标签解析类型
const (
	iccLUTMft1 = uint8(1)
	iccLUTMft2 = uint8(2)
	iccLUTMAB  = uint8(3)
	iccLUTMBA  = uint8(4)
)

// iccD50WhiteXYZ 保存ICC标准D50白点CIE XYZ参考坐标
var iccD50WhiteXYZ = [3]float64{0.96420288, 1.0, 0.82490540}

// iccD65WhiteXYZ 保存CIE D65标准白点XYZ参考坐标
var iccD65WhiteXYZ = [3]float64{0.95047, 1.0, 1.08883}

// builtinCMS 实现支持ICC v2/v4 CLUT（mft1/mft2/mAB/mBA）与Matrix-TRC的内置色彩管理系统
type builtinCMS struct{}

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

// iccProfileParsed 表示解析后的完整ICC配置文件（支持Matrix-TRC、CLUT、白点与色度适配）
type iccProfileParsed struct {
	colorSpace string
	intent     RenderingIntent
	hasWtpt    bool
	wtpt       [3]float64
	hasChad    bool
	chad       mat3
	mtrc       *iccMatrixTRC
	a2b        [3]*iccLUTPipeline
	b2a        [3]*iccLUTPipeline
}

// NewBuiltinCMS 创建内置纯Go ICC v2/v4色彩管理系统，支持Matrix-TRC、mft1/mft2与mAB/mBA多维CLUT及CMYK/Lab转换
// 返回: ColorManagementSystem 内置色彩管理系统实例
func NewBuiltinCMS() ColorManagementSystem {
	return builtinCMS{}
}

// Transform 将输入像素平面从源色彩编码或ICC配置经CIE XYZ D50连接空间转换至目标色彩编码或ICC配置
// 入参: srcCE 源色彩编码, srcICC 源ICC配置字节, dstCE 目标色彩编码, dstICC 目标ICC配置字节, planes 输入通道平面切片, numColor 源主色通道数
// 返回: [][]float32 转换后的通道平面切片, bool 是否成功完成色彩转换
func (builtinCMS) Transform(srcCE ColorEncoding, srcICC []byte, dstCE ColorEncoding, dstICC []byte, planes [][]float32, numColor int) ([][]float32, bool) {
	if len(planes) < numColor || numColor < 1 || len(planes[0]) == 0 {
		return nil, false
	}
	n := len(planes[0])
	var srcProf *iccProfileParsed
	if len(srcICC) > 0 {
		srcProf = parseFullICCProfile(srcICC)
		if srcProf == nil {
			return nil, false
		}
	}
	var dstProf *iccProfileParsed
	if len(dstICC) > 0 {
		dstProf = parseFullICCProfile(dstICC)
		if dstProf == nil {
			return nil, false
		}
	}
	intent := dstCE.RenderingIntent
	if dstCE.WantICC && dstProf != nil {
		intent = dstProf.intent
	}
	xyzX := make([]float64, n)
	xyzY := make([]float64, n)
	xyzZ := make([]float64, n)
	if srcProf != nil {
		if !srcProf.toXYZD50(planes, numColor, intent, xyzX, xyzY, xyzZ) {
			return nil, false
		}
	} else {
		if !enumPlanesToXYZD50(srcCE, planes, numColor, xyzX, xyzY, xyzZ) {
			return nil, false
		}
	}
	var outColor [][]float32
	if dstProf != nil {
		var ok bool
		outColor, ok = dstProf.fromXYZD50(xyzX, xyzY, xyzZ, intent)
		if !ok {
			return nil, false
		}
	} else {
		var ok bool
		outColor, ok = enumPlanesFromXYZD50(dstCE, xyzX, xyzY, xyzZ)
		if !ok {
			return nil, false
		}
	}
	numExtra := len(planes) - numColor
	outPlanes := make([][]float32, len(outColor)+numExtra)
	copy(outPlanes, outColor)
	for e := range numExtra {
		outPlanes[len(outColor)+e] = append([]float32(nil), planes[numColor+e]...)
	}
	return outPlanes, true
}

// parseFullICCProfile 解析完整ICC v2/v4配置文件中的色空签名、白点、色度适配、Matrix-TRC及全部A2B/B2A CLUT标签
// 入参: raw 原始ICC配置文件字节切片
// 返回: *iccProfileParsed 解析后的ICC配置对象，格式非法或缺少有效变换时返回nil
func parseFullICCProfile(raw []byte) *iccProfileParsed {
	if len(raw) < 132 {
		return nil
	}
	cs := string(raw[16:20])
	pcsStr := string(raw[20:24])
	var pcs uint8
	switch pcsStr {
	case "XYZ ":
		pcs = iccPCSXYZ
	case "Lab ":
		pcs = iccPCSLab
	default:
		return nil
	}
	tagCount := int(binary.BigEndian.Uint32(raw[128:132]))
	if tagCount <= 0 || tagCount > 4096 || 132+tagCount*12 > len(raw) {
		return nil
	}
	prof := &iccProfileParsed{
		colorSpace: cs,
		intent:     RenderingIntent(binary.BigEndian.Uint32(raw[64:68]) & 3),
	}
	tags := make(map[string][]byte, tagCount)
	for i := range tagCount {
		base := 132 + i*12
		sig := string(raw[base : base+4])
		off := int(binary.BigEndian.Uint32(raw[base+4 : base+8]))
		sz := int(binary.BigEndian.Uint32(raw[base+8 : base+12]))
		if off < 128 || sz <= 0 || off+sz > len(raw) {
			continue
		}
		tags[sig] = raw[off : off+sz]
	}
	if wt, ok := tags["wtpt"]; ok && len(wt) >= 20 && string(wt[:4]) == "XYZ " {
		prof.hasWtpt = true
		prof.wtpt = [3]float64{
			s15Fixed16(wt[8:12]),
			s15Fixed16(wt[12:16]),
			s15Fixed16(wt[16:20]),
		}
	}
	if ch, ok := tags["chad"]; ok && len(ch) >= 44 && string(ch[:4]) == "sf32" {
		prof.hasChad = true
		for i := range 9 {
			prof.chad[i] = s15Fixed16(ch[8+i*4 : 12+i*4])
		}
	}
	a2bNames := [3]string{"A2B0", "A2B1", "A2B2"}
	b2aNames := [3]string{"B2A0", "B2A1", "B2A2"}
	hasLUT := false
	for i := range 3 {
		if d, ok := tags[a2bNames[i]]; ok {
			if p := parseICCLUTTag(d, pcs, cs, true); p != nil {
				prof.a2b[i] = p
				hasLUT = true
			}
		}
		if d, ok := tags[b2aNames[i]]; ok {
			if p := parseICCLUTTag(d, pcs, cs, false); p != nil {
				prof.b2a[i] = p
				hasLUT = true
			}
		}
	}
	prof.mtrc = parseICCMatrixTRCBasic(tags, cs, pcs)
	if !hasLUT && prof.mtrc == nil {
		return nil
	}
	return prof
}

// parseICCMatrixTRCBasic 从已索引的ICC标签表解析RGB或灰度Matrix-TRC模型（不排斥同时含CLUT的配置）
// 入参: tags ICC标签签名与载荷映射表, cs 设备色彩空间签名, pcs 连接空间编码
// 返回: *iccMatrixTRC 解析后的Matrix-TRC模型，不支持时返回nil
func parseICCMatrixTRCBasic(tags map[string][]byte, cs string, pcs uint8) *iccMatrixTRC {
	if cs == "GRAY" {
		kTRC, ok := tags["kTRC"]
		if !ok {
			return nil
		}
		c, ok := parseICCCurveTag(kTRC)
		if !ok {
			return nil
		}
		return &iccMatrixTRC{
			isGray:    true,
			iccToSRGB: mat3{1, 0, 0, 0, 1, 0, 0, 0, 1},
			trc:       [3]iccCurve{c, c, c},
		}
	}
	if cs != "RGB " || pcs != iccPCSXYZ {
		return nil
	}
	rXYZ, ok1 := tags["rXYZ"]
	gXYZ, ok2 := tags["gXYZ"]
	bXYZ, ok3 := tags["bXYZ"]
	rTRC, ok4 := tags["rTRC"]
	gTRC, ok5 := tags["gTRC"]
	bTRC, ok6 := tags["bTRC"]
	if !ok1 || !ok2 || !ok3 || !ok4 || !ok5 || !ok6 {
		return nil
	}
	if len(rXYZ) < 20 || len(gXYZ) < 20 || len(bXYZ) < 20 {
		return nil
	}
	if string(rXYZ[:4]) != "XYZ " || string(gXYZ[:4]) != "XYZ " || string(bXYZ[:4]) != "XYZ " {
		return nil
	}
	c0, ok1 := parseICCCurveTag(rTRC)
	c1, ok2 := parseICCCurveTag(gTRC)
	c2, ok3 := parseICCCurveTag(bTRC)
	if !ok1 || !ok2 || !ok3 {
		return nil
	}
	rgbToXYZD50 := mat3{
		s15Fixed16(rXYZ[8:12]), s15Fixed16(gXYZ[8:12]), s15Fixed16(bXYZ[8:12]),
		s15Fixed16(rXYZ[12:16]), s15Fixed16(gXYZ[12:16]), s15Fixed16(bXYZ[12:16]),
		s15Fixed16(rXYZ[16:20]), s15Fixed16(gXYZ[16:20]), s15Fixed16(bXYZ[16:20]),
	}
	adapt := bradfordAdaptXYZ(iccD50WhiteXYZ[0], iccD50WhiteXYZ[1], iccD50WhiteXYZ[2], iccD65WhiteXYZ[0], iccD65WhiteXYZ[1], iccD65WhiteXYZ[2])
	srgbToXYZ, ok := rgbToXYZMatrix(defaultColorEncoding(false))
	if !ok {
		return nil
	}
	xyzToSRGB, ok := mat3Inv(srgbToXYZ)
	if !ok {
		return nil
	}
	return &iccMatrixTRC{
		iccToSRGB: mat3Mul(xyzToSRGB, mat3Mul(adapt, rgbToXYZD50)),
		trc:       [3]iccCurve{c0, c1, c2},
	}
}

// parseICCLUTTag 解析ICC mft1、mft2、mAB或mBA查找表标签构造通用CLUT管线
// 入参: data 标签完整字节载荷, pcs 连接空间编码, inputSpace 设备色彩空间签名, isAToB 是否为设备到PCS方向
// 返回: *iccLUTPipeline 解析后的查找表管线，格式不支持或非法时返回nil
func parseICCLUTTag(data []byte, pcs uint8, inputSpace string, isAToB bool) *iccLUTPipeline {
	if len(data) < 32 {
		return nil
	}
	sig := string(data[:4])
	switch sig {
	case "mft1":
		return parseICCMft(data, false, pcs, inputSpace, isAToB)
	case "mft2":
		return parseICCMft(data, true, pcs, inputSpace, isAToB)
	case "mAB ":
		return parseICCMAB(data, true, pcs)
	case "mBA ":
		return parseICCMAB(data, false, pcs)
	default:
		return nil
	}
}

// parseICCMft 解析ICC v2 mft1（8位）或mft2（16位）查找表标签
// 入参: data 标签完整字节载荷, is16 是否为16位mft2格式, pcs 连接空间编码, inputSpace 设备色彩空间签名, isAToB 是否为A2B方向
// 返回: *iccLUTPipeline 解析后的查找表管线，非法或超限时返回nil
func parseICCMft(data []byte, is16 bool, pcs uint8, inputSpace string, isAToB bool) *iccLUTPipeline {
	if len(data) < 52 {
		return nil
	}
	inCh := int(data[8])
	outCh := int(data[9])
	gridPts := int(data[10])
	if inCh < 1 || inCh > 4 || outCh < 1 || outCh > 4 || gridPts < 2 || gridPts > 65 {
		return nil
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
		if inEnt < 2 || inEnt > 4096 || outEnt < 2 || outEnt > 4096 {
			return nil
		}
		off = 52
	}
	clutNodes := uint64(1)
	for range inCh {
		clutNodes *= uint64(gridPts)
	}
	clutSamples := clutNodes * uint64(outCh)
	if clutSamples > 1<<24 {
		return nil
	}
	elemBytes := 1
	if is16 {
		elemBytes = 2
	}
	need := uint64(off) + uint64(inCh*inEnt+outCh*outEnt)*uint64(elemBytes) + clutSamples*uint64(elemBytes)
	if need > uint64(len(data)) {
		return nil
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
	clut := make([]float64, clutSamples)
	for i := range clut {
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
	}
}

// parseICCMAB 解析ICC v4 lutAToBType（mAB）或lutBToAType（mBA）查找表标签
// 入参: data 标签完整字节载荷, isAToB 为真时按mAB解析否则按mBA解析, pcs 连接空间编码
// 返回: *iccLUTPipeline 解析后的查找表管线，非法或超限时返回nil
func parseICCMAB(data []byte, isAToB bool, pcs uint8) *iccLUTPipeline {
	if len(data) < 32 {
		return nil
	}
	inCh := int(data[8])
	outCh := int(data[9])
	if inCh < 1 || inCh > 4 || outCh < 1 || outCh > 4 {
		return nil
	}
	offB := int(binary.BigEndian.Uint32(data[12:16]))
	offMat := int(binary.BigEndian.Uint32(data[16:20]))
	offM := int(binary.BigEndian.Uint32(data[20:24]))
	offCLUT := int(binary.BigEndian.Uint32(data[24:28]))
	offA := int(binary.BigEndian.Uint32(data[28:32]))
	parseCurves := func(off, count int) ([]iccCurve, bool) {
		if off == 0 {
			return nil, true
		}
		if off < 32 || off >= len(data) {
			return nil, false
		}
		cs := make([]iccCurve, count)
		pos := off
		for i := range count {
			if pos+12 > len(data) {
				return nil, false
			}
			c, ok := parseICCCurveTag(data[pos:])
			if !ok {
				return nil, false
			}
			cs[i] = c
			step := iccCurveTagByteLen(data[pos:])
			if step <= 0 || pos+step > len(data) {
				return nil, false
			}
			pos += (step + 3) &^ 3
		}
		return cs, true
	}
	bCount := outCh
	aCount := inCh
	if !isAToB {
		bCount = inCh
		aCount = outCh
	}
	bCurves, ok := parseCurves(offB, bCount)
	if !ok {
		return nil
	}
	aCurves, ok := parseCurves(offA, aCount)
	if !ok {
		return nil
	}
	mCurves, ok := parseCurves(offM, bCount)
	if !ok {
		return nil
	}
	var hasMat bool
	var mat mat3
	var matOff [3]float64
	if offMat != 0 {
		if offMat < 32 || offMat+48 > len(data) {
			return nil
		}
		hasMat = true
		for i := range 9 {
			mat[i] = s15Fixed16(data[offMat+i*4 : offMat+4+i*4])
		}
		for i := range 3 {
			matOff[i] = s15Fixed16(data[offMat+36+i*4 : offMat+40+i*4])
		}
	}
	var grid [4]int
	var clut []float64
	var prec int
	if offCLUT != 0 {
		if offCLUT < 32 || offCLUT+20 > len(data) {
			return nil
		}
		prec = int(data[offCLUT+16])
		if prec != 1 && prec != 2 {
			return nil
		}
		nodes := uint64(1)
		for d := range inCh {
			g := int(data[offCLUT+d])
			if g < 2 || g > 65 {
				return nil
			}
			grid[d] = g
			nodes *= uint64(g)
		}
		samples := nodes * uint64(outCh)
		if samples > 1<<24 || uint64(offCLUT+20)+samples*uint64(prec) > uint64(len(data)) {
			return nil
		}
		clut = make([]float64, samples)
		pos := offCLUT + 20
		for i := range clut {
			if prec == 2 {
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
	}
}

// iccCurveTagByteLen 计算单个curv或para曲线子标签占用的实际字节长度
// 入参: data 从曲线子标签起始位置开始的字节切片
// 返回: int 曲线子标签字节长度，格式非法时返回0
func iccCurveTagByteLen(data []byte) int {
	if len(data) < 12 {
		return 0
	}
	switch string(data[:4]) {
	case "curv":
		cnt := int(binary.BigEndian.Uint32(data[8:12]))
		if cnt < 0 || cnt > 65536 {
			return 0
		}
		return 12 + cnt*2
	case "para":
		ft := binary.BigEndian.Uint16(data[8:10])
		paramCounts := [5]int{1, 3, 4, 5, 7}
		if int(ft) >= len(paramCounts) {
			return 0
		}
		return 12 + paramCounts[ft]*4
	default:
		return 0
	}
}

// evalCLUT 对多维查找表执行1至4维线性插值并输出目标通道数组
// 入参: in 归一化[0,1]输入通道向量
// 返回: [4]float64 插值后的输出通道向量
func (p *iccLUTPipeline) evalCLUT(in [4]float64) [4]float64 {
	var out [4]float64
	if len(p.clutData) == 0 {
		return in
	}
	var idx0, idx1 [4]int
	var frac [4]float64
	for d := range p.inCh {
		g := p.grid[d]
		x := clamp01(in[d]) * float64(g-1)
		i0 := int(math.Floor(x))
		if i0 >= g-1 {
			i0 = g - 1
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

// eval 对单个像素向量执行完整的ICC CLUT查找表管线变换
// 入参: in 归一化输入通道向量
// 返回: [4]float64 归一化输出通道向量
func (p *iccLUTPipeline) eval(in [4]float64) [4]float64 {
	v := in
	switch p.kind {
	case iccLUTMft1, iccLUTMft2:
		if p.hasMat {
			v[0], v[1], v[2] = mat3Vec(p.mat, v[0], v[1], v[2])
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
				v[c] = p.inCurves[c].toLinear(v[c])
			}
		}
		if len(p.clutData) > 0 {
			v = p.evalCLUT(v)
		}
		if len(p.mCurves) == p.outCh {
			for c := range p.outCh {
				v[c] = p.mCurves[c].toLinear(v[c])
			}
		}
		if p.hasMat && p.outCh >= 3 {
			x, y, z := mat3Vec(p.mat, v[0], v[1], v[2])
			v[0], v[1], v[2] = x+p.matOff[0], y+p.matOff[1], z+p.matOff[2]
		}
		if len(p.outCurves) == p.outCh {
			for c := range p.outCh {
				v[c] = p.outCurves[c].toLinear(v[c])
			}
		}
	case iccLUTMBA:
		if len(p.inCurves) == p.inCh {
			for c := range p.inCh {
				v[c] = p.inCurves[c].toLinear(v[c])
			}
		}
		if p.hasMat && p.inCh >= 3 {
			x, y, z := mat3Vec(p.mat, v[0], v[1], v[2])
			v[0], v[1], v[2] = x+p.matOff[0], y+p.matOff[1], z+p.matOff[2]
		}
		if len(p.mCurves) == p.inCh {
			for c := range p.inCh {
				v[c] = p.mCurves[c].toLinear(v[c])
			}
		}
		if len(p.clutData) > 0 {
			v = p.evalCLUT(v)
		}
		if len(p.outCurves) == p.outCh {
			for c := range p.outCh {
				v[c] = p.outCurves[c].toLinear(v[c])
			}
		}
	}
	return v
}

// pickA2B 按渲染意图选择最匹配的A2B查找表并按ICC规范回退至A2B0
// 入参: intent 目标渲染意图
// 返回: *iccLUTPipeline 选中的A2B管线，不存在时返回nil
func (p *iccProfileParsed) pickA2B(intent RenderingIntent) *iccLUTPipeline {
	idx := 0
	switch intent {
	case IntentRelative, IntentAbsolute:
		idx = 1
	case IntentSaturation:
		idx = 2
	}
	if p.a2b[idx] != nil {
		return p.a2b[idx]
	}
	for i := range 3 {
		if p.a2b[i] != nil {
			return p.a2b[i]
		}
	}
	return nil
}

// pickB2A 按渲染意图选择最匹配的B2A查找表并按ICC规范回退至B2A0
// 入参: intent 目标渲染意图
// 返回: *iccLUTPipeline 选中的B2A管线，不存在时返回nil
func (p *iccProfileParsed) pickB2A(intent RenderingIntent) *iccLUTPipeline {
	idx := 0
	switch intent {
	case IntentRelative, IntentAbsolute:
		idx = 1
	case IntentSaturation:
		idx = 2
	}
	if p.b2a[idx] != nil {
		return p.b2a[idx]
	}
	for i := range 3 {
		if p.b2a[i] != nil {
			return p.b2a[i]
		}
	}
	return nil
}

// toXYZD50 将源ICC设备像素平面转换至CIE XYZ D50连接空间
// 入参: planes 输入通道平面切片, numColor 源主色通道数, intent 渲染意图, xyzX 输出X分量, xyzY 输出Y分量, xyzZ 输出Z分量
// 返回: bool 是否成功完成转换
func (p *iccProfileParsed) toXYZD50(planes [][]float32, numColor int, intent RenderingIntent, xyzX, xyzY, xyzZ []float64) bool {
	n := len(xyzX)
	lut := p.pickA2B(intent)
	if lut != nil {
		if p.colorSpace == "CMYK" {
			if len(planes) < 4 || lut.inCh != 4 {
				return false
			}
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
		} else {
			for i := range n {
				var in [4]float64
				for c := range lut.inCh {
					srcC := min(c, numColor-1)
					in[c] = clamp01(float64(planes[srcC][i]))
				}
				out := lut.eval(in)
				xyzX[i], xyzY[i], xyzZ[i] = iccPCSToXYZD50(out, lut.pcs, lut.kind)
			}
		}
		p.applyAbsIntentSrc(intent, xyzX, xyzY, xyzZ)
		return true
	}
	if p.mtrc == nil {
		return false
	}
	if p.mtrc.isGray || numColor == 1 {
		for i := range n {
			lv := p.mtrc.trc[0].toLinear(float64(planes[0][i]))
			xyzX[i] = lv * iccD50WhiteXYZ[0]
			xyzY[i] = lv * iccD50WhiteXYZ[1]
			xyzZ[i] = lv * iccD50WhiteXYZ[2]
		}
		p.applyAbsIntentSrc(intent, xyzX, xyzY, xyzZ)
		return true
	}
	srgbToXYZ, ok := rgbToXYZMatrix(defaultColorEncoding(false))
	if !ok {
		return false
	}
	adaptD65ToD50 := bradfordAdaptXYZ(iccD65WhiteXYZ[0], iccD65WhiteXYZ[1], iccD65WhiteXYZ[2], iccD50WhiteXYZ[0], iccD50WhiteXYZ[1], iccD50WhiteXYZ[2])
	toXYZD50Mat := mat3Mul(adaptD65ToD50, mat3Mul(srgbToXYZ, p.mtrc.iccToSRGB))
	for i := range n {
		lr := p.mtrc.trc[0].toLinear(float64(planes[0][i]))
		lg := p.mtrc.trc[1].toLinear(float64(planes[1][i]))
		lb := p.mtrc.trc[2].toLinear(float64(planes[2][i]))
		xyzX[i], xyzY[i], xyzZ[i] = mat3Vec(toXYZD50Mat, lr, lg, lb)
	}
	p.applyAbsIntentSrc(intent, xyzX, xyzY, xyzZ)
	return true
}

// fromXYZD50 将CIE XYZ D50连接空间像素转换至目标ICC设备色彩空间平面
// 入参: xyzX 输入X分量, xyzY 输入Y分量, xyzZ 输入Z分量, intent 渲染意图
// 返回: [][]float32 目标设备色彩通道平面, bool 是否成功完成转换
func (p *iccProfileParsed) fromXYZD50(xyzX, xyzY, xyzZ []float64, intent RenderingIntent) ([][]float32, bool) {
	n := len(xyzX)
	p.applyAbsIntentDst(intent, xyzX, xyzY, xyzZ)
	lut := p.pickB2A(intent)
	if lut != nil && lut.inCh == 3 {
		outCh := lut.outCh
		if p.colorSpace == "CMYK" && outCh == 4 {
			out := make([][]float32, 4)
			for c := range 4 {
				out[c] = make([]float32, n)
			}
			for i := range n {
				in := xyzD50ToICCPCS(xyzX[i], xyzY[i], xyzZ[i], lut.pcs, lut.kind)
				res := lut.eval(in)
				for c := range 4 {
					out[c][i] = float32(1.0 - clamp01(res[c]))
				}
			}
			return out, true
		}
		if outCh == 1 || outCh == 3 {
			out := make([][]float32, outCh)
			for c := range outCh {
				out[c] = make([]float32, n)
			}
			for i := range n {
				in := xyzD50ToICCPCS(xyzX[i], xyzY[i], xyzZ[i], lut.pcs, lut.kind)
				res := lut.eval(in)
				for c := range outCh {
					out[c][i] = float32(res[c])
				}
			}
			return out, true
		}
	}
	if p.mtrc == nil {
		return nil, false
	}
	if p.mtrc.isGray {
		out := make([]float32, n)
		for i := range n {
			out[i] = float32(p.mtrc.trc[0].fromLinear(xyzY[i]))
		}
		return [][]float32{out}, true
	}
	srgbToXYZ, ok := rgbToXYZMatrix(defaultColorEncoding(false))
	if !ok {
		return nil, false
	}
	adaptD65ToD50 := bradfordAdaptXYZ(iccD65WhiteXYZ[0], iccD65WhiteXYZ[1], iccD65WhiteXYZ[2], iccD50WhiteXYZ[0], iccD50WhiteXYZ[1], iccD50WhiteXYZ[2])
	toXYZD50Mat := mat3Mul(adaptD65ToD50, mat3Mul(srgbToXYZ, p.mtrc.iccToSRGB))
	fromXYZD50Mat, ok := mat3Inv(toXYZD50Mat)
	if !ok {
		return nil, false
	}
	r := make([]float32, n)
	g := make([]float32, n)
	b := make([]float32, n)
	for i := range n {
		lr, lg, lb := mat3Vec(fromXYZD50Mat, xyzX[i], xyzY[i], xyzZ[i])
		r[i] = float32(p.mtrc.trc[0].fromLinear(lr))
		g[i] = float32(p.mtrc.trc[1].fromLinear(lg))
		b[i] = float32(p.mtrc.trc[2].fromLinear(lb))
	}
	return [][]float32{r, g, b}, true
}

// mediaWhiteXYZ 计算绝对色度意图所需的实际媒体白点XYZ，若v4白点已适配为D50则经chad逆矩阵还原
// 返回: [3]float64 媒体白点CIE XYZ坐标, bool 是否存在有效媒体白点
func (p *iccProfileParsed) mediaWhiteXYZ() ([3]float64, bool) {
	if !p.hasWtpt || p.wtpt[0] <= 1e-6 || p.wtpt[1] <= 1e-6 || p.wtpt[2] <= 1e-6 {
		return [3]float64{}, false
	}
	mw := p.wtpt
	nearD50 := math.Abs(mw[0]-iccD50WhiteXYZ[0]) < 1e-3 && math.Abs(mw[1]-iccD50WhiteXYZ[1]) < 1e-3 && math.Abs(mw[2]-iccD50WhiteXYZ[2]) < 1e-3
	if nearD50 && p.hasChad {
		if invChad, ok := mat3Inv(p.chad); ok {
			x, y, z := mat3Vec(invChad, mw[0], mw[1], mw[2])
			if x > 1e-6 && y > 1e-6 && z > 1e-6 {
				mw = [3]float64{x, y, z}
			}
		}
	}
	return mw, true
}

// applyAbsIntentSrc 在绝对色度渲染意图下按ICC Annex D.3.2利用媒体白点将D50相对XYZ缩放为绝对色度XYZ
// 入参: intent 渲染意图, xyzX X分量切片, xyzY Y分量切片, xyzZ Z分量切片
func (p *iccProfileParsed) applyAbsIntentSrc(intent RenderingIntent, xyzX, xyzY, xyzZ []float64) {
	if intent != IntentAbsolute {
		return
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

// applyAbsIntentDst 在绝对色度渲染意图下按ICC Annex D.3.2将绝对XYZ按目标媒体白点逆缩放回D50相对XYZ
// 入参: intent 渲染意图, xyzX X分量切片, xyzY Y分量切片, xyzZ Z分量切片
func (p *iccProfileParsed) applyAbsIntentDst(intent RenderingIntent, xyzX, xyzY, xyzZ []float64) {
	if intent != IntentAbsolute {
		return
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

// enumPlanesToXYZD50 将枚举ColorEncoding像素平面经EOTF与色度适配转换至CIE XYZ D50
// 入参: ce 源枚举色彩编码, planes 输入通道平面切片, numColor 源主色通道数, xyzX 输出X分量, xyzY 输出Y分量, xyzZ 输出Z分量
// 返回: bool 是否成功完成转换
func enumPlanesToXYZD50(ce ColorEncoding, planes [][]float32, numColor int, xyzX, xyzY, xyzZ []float64) bool {
	n := len(xyzX)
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
	if ce.ColorSpace == ColorSpaceXYB {
		xybToLinearSRGB(r, g, b, defaultOpsinInverseMatrix, 255.0)
		ce = defaultColorEncoding(false)
		ce.TransferFunction = TransferLinear
	} else {
		applyTransferEOTF(r, g, b, ce, 255.0)
	}
	if ce.ColorSpace == ColorSpaceGray || numColor == 1 {
		for i := range n {
			lv := float64(r[i])
			xyzX[i] = lv * iccD50WhiteXYZ[0]
			xyzY[i] = lv * iccD50WhiteXYZ[1]
			xyzZ[i] = lv * iccD50WhiteXYZ[2]
		}
		return true
	}
	rgbXYZ, ok := rgbToXYZMatrix(ce)
	if !ok {
		return false
	}
	wx, wy, wz := xyToXYZ(whitePointXY(ce))
	adapt := bradfordAdaptXYZ(wx, wy, wz, iccD50WhiteXYZ[0], iccD50WhiteXYZ[1], iccD50WhiteXYZ[2])
	m := mat3Mul(adapt, rgbXYZ)
	for i := range n {
		xyzX[i], xyzY[i], xyzZ[i] = mat3Vec(m, float64(r[i]), float64(g[i]), float64(b[i]))
	}
	return true
}

// enumPlanesFromXYZD50 将CIE XYZ D50坐标经色度适配与OETF转换至枚举ColorEncoding像素平面
// 入参: ce 目标枚举色彩编码, xyzX 输入X分量, xyzY 输入Y分量, xyzZ 输入Z分量
// 返回: [][]float32 转换后的目标色彩通道平面, bool 是否成功完成转换
func enumPlanesFromXYZD50(ce ColorEncoding, xyzX, xyzY, xyzZ []float64) ([][]float32, bool) {
	n := len(xyzX)
	if ce.ColorSpace == ColorSpaceGray {
		g := make([]float32, n)
		for i := range n {
			g[i] = float32(xyzY[i])
		}
		applyTransferOETF(g, nil, nil, ce, 255.0)
		return [][]float32{g}, true
	}
	rgbXYZ, ok := rgbToXYZMatrix(ce)
	if !ok {
		return nil, false
	}
	wx, wy, wz := xyToXYZ(whitePointXY(ce))
	adapt := bradfordAdaptXYZ(wx, wy, wz, iccD50WhiteXYZ[0], iccD50WhiteXYZ[1], iccD50WhiteXYZ[2])
	fromD50, ok := mat3Inv(mat3Mul(adapt, rgbXYZ))
	if !ok {
		return nil, false
	}
	r := make([]float32, n)
	g := make([]float32, n)
	b := make([]float32, n)
	for i := range n {
		lr, lg, lb := mat3Vec(fromD50, xyzX[i], xyzY[i], xyzZ[i])
		r[i], g[i], b[i] = float32(lr), float32(lg), float32(lb)
	}
	applyTransferOETF(r, g, b, ce, 255.0)
	return [][]float32{r, g, b}, true
}
