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
	"encoding/binary"
	"io"
	"math"
	"math/bits"

	"github.com/andybalholm/brotli"
)

// jpegZigzag 保存JPEG中8x8块从之字形扫描顺序到行主序索引的映射表
var jpegZigzag = [64]uint8{
	0, 1, 8, 16, 9, 2, 3, 10,
	17, 24, 32, 25, 18, 11, 4, 5,
	12, 19, 26, 33, 40, 48, 41, 34,
	27, 20, 13, 6, 7, 14, 21, 28,
	35, 42, 49, 56, 57, 50, 43, 36,
	29, 22, 15, 23, 30, 37, 44, 51,
	58, 59, 52, 45, 38, 31, 39, 46,
	53, 60, 61, 54, 47, 55, 62, 63,
}

// jbrdAppMarker 表示jbrd盒中记录的单个JPEG应用标记段类型与字节长度
type jbrdAppMarker struct {
	typ    uint32
	length uint32
}

// jbrdQuantTable 表示jbrd盒中记录的JPEG量化表精度、索引与段末标记
type jbrdQuantTable struct {
	precision uint8
	index     uint8
	isLast    bool
}

// jbrdHuffmanCode 表示jbrd盒中记录的JPEG哈夫曼表类别、编号、码长计数与符号列表
type jbrdHuffmanCode struct {
	isAC   bool
	id     uint8
	isLast bool
	counts [17]uint32
	values []uint32
}

// jbrdScanComp 表示JPEG扫描段内单个分量的索引及其直流与交流哈夫曼表编号
type jbrdScanComp struct {
	compIdx  uint8
	acTblIdx uint8
	dcTblIdx uint8
}

// jbrdScanInfo 表示jbrd盒中记录的JPEG扫描头谱选择、逐次逼近与分量配置
type jbrdScanInfo struct {
	numComps       uint8
	ss             uint8
	se             uint8
	al             uint8
	ah             uint8
	components     []jbrdScanComp
	lastNeededPass uint32
}

// jbrdExtraZeroRun 表示JPEG熵编码中需额外保留的16连零ZRL游程数量及所在块索引
type jbrdExtraZeroRun struct {
	numRuns  uint32
	blockIdx uint32
}

// jbrdScanMoreInfo 表示JPEG单次扫描中用于比特级重建的EOB游程重置点与额外零游程列表
type jbrdScanMoreInfo struct {
	resetPoints   []uint32
	extraZeroRuns []jbrdExtraZeroRun
}

// jbrdData 保存JPEG无损重建盒jbrd解析后的标记序列、表定义、扫描元数据及载荷数据
type jbrdData struct {
	isGrey          bool
	markers         []uint8
	appMarkers      []jbrdAppMarker
	comLengths      []uint32
	quantTables     []jbrdQuantTable
	compType        uint8
	numComp         int
	compIDs         []uint8
	compQIdx        []uint8
	huffCodes       []jbrdHuffmanCode
	scans           []jbrdScanInfo
	hasDRI          bool
	restartInterval uint16
	scanMore        []jbrdScanMoreInfo
	intermarkerLens []uint32
	tailDataLen     uint32
	hasPadding      bool
	paddingBits     []bool
	appData         [][]byte
	comData         [][]byte
	intermarkerData [][]byte
	tailData        []byte
}

// jpegHuffEncTable 保存JPEG编码端按符号索引的哈夫曼码字与码长
type jpegHuffEncTable struct {
	codes [256]uint16
	lens  [256]uint8
}

// jpegBitWriter 实现带0xFF字节填充转义与可选原始填充位回放的JPEG熵编码位写入器
type jpegBitWriter struct {
	out        *bytes.Buffer
	buf        uint64
	nbits      int
	hasPadding bool
	padBits    []bool
	padPos     int
}

// jpegHuffDecTable 保存JPEG解码端按码长索引的规范哈夫曼最小码、最大码、偏移指针与符号表
type jpegHuffDecTable struct {
	maxCode [17]int32
	valPtr  [17]int32
	minCode [17]int32
	values  []uint8
	valid   bool
}

// jpegBitReader 实现支持0xFF00字节反转义与标记截断检测的JPEG熵编码位读取器
type jpegBitReader struct {
	data     []byte
	pos      int
	buf      uint64
	nbits    int
	fakeBits int
	hitMark  uint8
	markPos  int
	overread bool
}

// parsedJPEG 保存待无损转码的JPEG图像尺寸、位深、量化表、DCT系数、元标记及ICC/Exif/XMP信息
type parsedJPEG struct {
	width, height  int
	precision      uint8
	isProgressive  bool
	hasAPP0        bool
	hasAdobeAPP14  bool
	adobeTransform uint8
	jd             *jbrdData
	hSamp, vSamp   []int
	compBlocksW    []int
	compBlocksH    []int
	compCoeffs     [][][64]int32
	quantVals      [4][64]int32
	iccChunks      map[int][]byte
	iccTotal       int
	iccInvalid     bool
	iccSeqOrder    []int
	iccAppIdxs     []int
	exifAppIdxs    []int
	xmpAppIdxs     []int
	exifs          [][]byte
	xmls           [][]byte
	jumbfs         [][]byte
}

// ReconstructJPEG 从JXL容器读取并比特级无损重建原始JPEG写入w
// 入参: ctx 控制取消的Context, w 输出目标写入器, r JXL容器输入读取器, opts 可选解码选项
// 返回: error 解码、重建或写入错误
func ReconstructJPEG(ctx context.Context, w io.Writer, r io.Reader, opts *DecodeOptions) error {
	dec, err := NewDecoder(ctx, r, opts)
	if err != nil {
		return err
	}
	defer dec.Close()
	return dec.ReconstructJPEG(ctx, w)
}

// TranscodeJPEG 将任意合规Baseline/Progressive JPEG比特级无损转码为带jbrd盒的JXL容器并写入w
// 入参: ctx 控制取消的Context, w JXL容器输出写入器, r 原始JPEG输入读取器, opts 可选JPEG转码选项
// 返回: error 读取、解析、编码或写入错误
func TranscodeJPEG(ctx context.Context, w io.Writer, r io.Reader, opts *JPEGTranscodeOptions) error {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return err
	}
	if w == nil || r == nil {
		return formatErr("jpeg", "nil writer or reader")
	}
	var o JPEGTranscodeOptions
	if opts != nil {
		o = *opts
	}
	if o.Workers < 0 {
		return formatErr("jpeg", "negative Workers")
	}
	if o.BrotliEffort < 0 || o.BrotliEffort > 11 {
		return formatErr("jpeg", "BrotliEffort must be in [0, 11]")
	}
	if o.PartialCodestreamSize < 0 {
		return formatErr("jpeg", "negative PartialCodestreamSize")
	}
	raw, err := readAllWithLimits(ctx, r, o.Limits)
	if err != nil {
		return err
	}
	pj, err := parseJPEGForTranscode(raw, o.Limits, o.SkipReconstruction)
	if err != nil {
		return err
	}
	if pj.jd.numComp == 4 {
		if !o.SkipReconstruction {
			return unsupportedErr("jpeg", "4-component CMYK/YCCK JPEG requires SkipReconstruction")
		}
		return transcodeCMYKJPEG(ctx, w, pj, o)
	}
	hasWideSub := false
	for c := range pj.jd.numComp {
		if pj.hSamp[c] > 2 || pj.vSamp[c] > 2 {
			hasWideSub = true
			break
		}
	}
	if !o.SkipReconstruction && len(pj.jd.quantTables) > 3 {
		return unsupportedErr("jpeg", "jbrd supports at most 3 quantization tables")
	}
	usedQT := make([]bool, len(pj.jd.quantTables))
	for i, tq := range pj.jd.compQIdx {
		foundIdx := -1
		for qi, qt := range pj.jd.quantTables {
			if qt.index == tq {
				foundIdx = qi
				break
			}
		}
		if foundIdx < 0 {
			return formatErrf("jpeg", "missing quantization table %d", tq)
		}
		pj.jd.compQIdx[i] = uint8(foundIdx)
		usedQT[foundIdx] = true
	}
	if !o.SkipReconstruction {
		for qi, qt := range pj.jd.quantTables {
			if usedQT[qi] {
				continue
			}
			matchedByID := false
			for uj, uqt := range pj.jd.quantTables {
				if usedQT[uj] && uqt.index == qt.index {
					matchedByID = true
					break
				}
			}
			if !matchedByID && (qi == 0 || pj.quantVals[qt.index] != pj.quantVals[pj.jd.quantTables[qi-1].index]) {
				return unsupportedErr("jpeg", "JPEG contains non-trivial unused quantization table")
			}
		}
	}
	isRGB := false
	if pj.jd.numComp == 3 {
		if pj.hasAdobeAPP14 {
			isRGB = pj.adobeTransform == 0
		} else if !pj.hasAPP0 && pj.jd.compType == 2 {
			isRGB = true
		}
	}
	doYCbCr := !isRGB
	if pj.precision == 12 || hasWideSub || (!doYCbCr && o.SkipReconstruction && func() bool {
		for c := range pj.jd.numComp {
			if pj.hSamp[c] != 1 || pj.vSamp[c] != 1 {
				return true
			}
		}
		return false
	}()) {
		return transcodeDecodedJPEG(ctx, w, pj, isRGB, o)
	}
	if !doYCbCr {
		for c := range pj.jd.numComp {
			if pj.hSamp[c] != 1 || pj.vSamp[c] != 1 {
				return unsupportedErr("jpeg", "subsampling is only supported for YCbCr or grayscale JPEG")
			}
		}
	}
	ce := defaultColorEncoding(pj.jd.isGrey)
	var icc []byte
	iccSequential := !pj.iccInvalid && pj.iccTotal > 0 && len(pj.iccAppIdxs) == pj.iccTotal
	iccValid := func(p []byte) bool {
		if len(p) < 128 || string(p[36:40]) != "acsp" {
			return false
		}
		cs := string(p[16:20])
		if cs == "\x00\x00\x00\x00" {
			return true
		}
		if pj.jd.isGrey {
			return cs == "GRAY"
		}
		return cs == "RGB "
	}
	if iccSequential {
		var ib bytes.Buffer
		for i := range pj.iccTotal {
			if pj.iccSeqOrder[i] != i+1 {
				iccSequential = false
				break
			}
			ch, exists := pj.iccChunks[i+1]
			if !exists {
				iccSequential = false
				break
			}
			ib.Write(ch)
		}
		if iccSequential && ib.Len() > 0 && iccValid(ib.Bytes()) {
			icc = ib.Bytes()
			ce.WantICC = true
			if !o.SkipReconstruction {
				for _, appIdx := range pj.iccAppIdxs {
					pj.jd.appMarkers[appIdx].typ = 1
				}
			}
		} else {
			iccSequential = false
		}
	}
	if !iccSequential && !pj.iccInvalid && pj.iccTotal > 0 {
		var ib bytes.Buffer
		ok := true
		for i := 1; i <= pj.iccTotal; i++ {
			ch, exists := pj.iccChunks[i]
			if !exists {
				ok = false
				break
			}
			ib.Write(ch)
		}
		if ok && ib.Len() > 0 && iccValid(ib.Bytes()) {
			icc = ib.Bytes()
			ce.WantICC = true
		}
	}
	var outExifs [][]byte
	if o.SkipReconstruction {
		outExifs = pj.exifs
	} else if len(pj.exifAppIdxs) > 0 {
		pj.jd.appMarkers[pj.exifAppIdxs[0]].typ = 2
		outExifs = [][]byte{pj.exifs[0]}
	}
	var outXMLs [][]byte
	if o.SkipReconstruction {
		outXMLs = pj.xmls
	} else if len(pj.xmpAppIdxs) > 0 {
		pj.jd.appMarkers[pj.xmpAppIdxs[0]].typ = 3
		outXMLs = [][]byte{pj.xmls[0]}
	}
	if !o.SkipReconstruction && (iccSequential || len(outExifs) > 0 || len(outXMLs) > 0) {
		filtered := make([][]byte, 0, len(pj.jd.appData))
		for i, am := range pj.jd.appMarkers {
			if am.typ == 0 {
				filtered = append(filtered, pj.jd.appData[i])
			}
		}
		pj.jd.appData = filtered
	}
	orient := OrientationIdentity
	if len(outExifs) > 0 {
		orient = parseExifOrientation(outExifs[0])
	}
	mod16Bit := true
	for _, qt := range pj.jd.quantTables {
		if qt.precision != 0 {
			mod16Bit = false
			break
		}
	}
	hdr := &codestreamHeader{
		width:         uint32(pj.width),
		height:        uint32(pj.height),
		orientation:   orient,
		bitDepth:      BitDepth{BitsPerSample: 8},
		modular16Bit:  mod16Bit,
		xybEncoded:    false,
		colorEncoding: ce,
		toneMapping:   ToneMapping{IntensityTarget: 255.0},
		opsinMatrix:   defaultOpsinInverseMatrix,
		iccProfile:    icc,
	}
	var jup [3]uint8
	if doYCbCr {
		if pj.jd.numComp == 1 {
			hs, vs := pj.hSamp[0], pj.vSamp[0]
			var mode uint8
			switch {
			case hs == 2 && vs == 2:
				mode = 1
			case hs == 2 && vs == 1:
				mode = 2
			case hs == 1 && vs == 2:
				mode = 3
			}
			jup = [3]uint8{mode, mode, mode}
		} else {
			for c := range 3 {
				jxlCh := jpegCompToJXLChan(c, 3, true)
				hs, vs := pj.hSamp[c], pj.vSamp[c]
				switch {
				case hs == 2 && vs == 2:
					jup[jxlCh] = 1
				case hs == 2 && vs == 1:
					jup[jxlCh] = 2
				case hs == 1 && vs == 2:
					jup[jxlCh] = 3
				default:
					jup[jxlCh] = 0
				}
			}
		}
	}
	rf := defaultRestorationFilter()
	rf.Gaborish = false
	rf.EPFIters = 0
	passes := PassesInfo{NumPasses: 1}
	if pj.isProgressive && len(pj.jd.scans) > 1 {
		passes = PassesInfo{
			NumPasses:  2,
			NumDS:      1,
			Shift:      []uint8{0, 0},
			Downsample: []uint32{2},
			LastPass:   []uint32{0},
		}
		for i := range pj.jd.scans {
			si := &pj.jd.scans[i]
			inLow4x4 := true
			for k := int(si.ss); k <= int(si.se); k++ {
				p := jpegZigzag[k]
				if (p/8) >= 4 || (p%8) >= 4 {
					inLow4x4 = false
					break
				}
			}
			if inLow4x4 {
				si.lastNeededPass = 0
			} else {
				si.lastNeededPass = 1
			}
		}
	}
	fh := &frameHeader{
		frameType:      FrameRegular,
		encoding:       EncodingVarDCT,
		flags:          FlagSkipAdaptiveLFSmoothing,
		doYCbCr:        doYCbCr,
		jpegUpsampling: jup,
		upsampling:     1,
		groupSizeShift: 1,
		xQMScale:       2,
		bQMScale:       2,
		passes:         passes,
		width:          uint32(pj.width),
		height:         uint32(pj.height),
		blendingInfo:   BlendingInfo{Mode: BlendReplace},
		isLast:         true,
		restoration:    rf,
	}
	raw8 := &rawDequant8x8{denom: f16ToF32(0x1004)}
	for c := range 3 {
		for i := range 64 {
			raw8.mats[c][i] = 1
		}
	}
	var lfDequant [3]float32
	for c := range 3 {
		lfDequant[c] = 1.0 / (255.0 * 8.0)
	}
	const globalScale = uint32(65536)
	const quantLF = uint32(1)
	for c := range pj.jd.numComp {
		jxlCh := jpegCompToJXLChan(c, pj.jd.numComp, doYCbCr)
		qTbl := pj.quantVals[pj.jd.quantTables[pj.jd.compQIdx[c]].index]
		raw8.mats[jxlCh] = qTbl
		lfDequant[jxlCh] = float32(qTbl[0]) / (255.0 * 8.0)
	}
	q := vardctQuantizer{globalScale: globalScale, quantLF: quantLF}
	bctx := blockCtxMap{ctxMap: defaultBlockCtxMapValues, numBlockCtx: 15}
	corr := lfChannelCorr{colourFactor: 84, baseCorrX: 0, baseCorrB: 0, xFactorLF: 128, bFactorLF: 128}
	bwEst := uint64((pj.width + 7) / 8)
	bhEst := uint64((pj.height + 7) / 8)
	hiVD, vdMem := bits.Mul64(bwEst*bhEst, 3*256+32)
	if hiVD != 0 {
		vdMem = math.MaxUint64
	}
	if err := checkLimitsMemory(o.Limits, vdMem, "JPEG transcode VarDCT buffers"); err != nil {
		return err
	}
	vd := initVarDCTFrameData(fh, lfDequant, q, bctx, corr)
	for i := range vd.blockMeta {
		vd.blockMeta[i] = vardctBlockMeta{dctType: dct8x8, hfMul: 1, isStart: true}
	}
	for c := range pj.jd.numComp {
		jxlCh := jpegCompToJXLChan(c, pj.jd.numComp, doYCbCr)
		dcQF := raw8.mats[jxlCh][0]
		var dcOffset int32
		if !doYCbCr && dcQF > 0 {
			dcOffset = 1024 / dcQF
		}
		bw := vd.lfBlocksW[jxlCh]
		bh := vd.lfBlocksH[jxlCh]
		sbw := pj.compBlocksW[c]
		sbh := pj.compBlocksH[c]
		if !o.SkipReconstruction && (sbw > bw || sbh > bh) {
			for sy := range sbh {
				refY := min(sy, bh-1)
				for sx := range sbw {
					if sx < bw && sy < bh {
						continue
					}
					refX := min(sx, bw-1)
					if pj.compCoeffs[c][sy*sbw+sx] != pj.compCoeffs[c][refY*sbw+refX] {
						return unsupportedErr("jpeg", "JPEG MCU padding blocks exceed JXL block grid")
					}
				}
			}
		}
		for by := range bh {
			sy := min(by, sbh-1)
			for bx := range bw {
				sx := min(bx, sbw-1)
				src := &pj.compCoeffs[c][sy*sbw+sx]
				bi := by*bw + bx
				vd.lfQuant[jxlCh][bi] = src[0] + dcOffset
				var ac [64]int32
				anyAC := false
				for y := range 8 {
					for x := range 8 {
						if x == 0 && y == 0 {
							continue
						}
						v := src[y*8+x]
						if v != 0 {
							ac[x*8+y] = v
							anyAC = true
						}
					}
				}
				if anyAC {
					arr := make([]int32, 64)
					copy(arr, ac[:])
					vd.blockCoeffs[jxlCh][bi] = arr
				}
			}
		}
	}
	if o.UseCfL && pj.jd.numComp == 3 && !vd.anySub {
		applyJPEGForwardCfL(vd, raw8)
	}
	sections, err := encodeVarDCTCore(ctx, fh, hdr, vd, false, false, raw8, nil, nil, nil, o.Workers, 7)
	if err != nil {
		return err
	}
	csBW := newBitWriter(len(raw))
	if err := writeCodestreamHeader(csBW, hdr); err != nil {
		return err
	}
	csBW.zeroPadToByte()
	headerLen := len(csBW.bytes())
	if err := writeFrameHeader(csBW, fh, hdr); err != nil {
		return err
	}
	sizes := make([]uint32, len(sections))
	for i, s := range sections {
		sizes[i] = uint32(len(s))
	}
	if err := writeFrameTOC(csBW, sizes); err != nil {
		return err
	}
	for _, s := range sections {
		csBW.writeBytesAligned(s)
	}
	csBytes := csBW.bytes()
	level := uint8(5)
	if uint64(pj.width)*uint64(pj.height) > 1<<28 || len(icc) > 1<<22 || !mod16Bit {
		level = 10
	}
	var jbrdBytes []byte
	if o.SkipReconstruction {
		if len(outExifs) == 0 && len(outXMLs) == 0 && len(pj.jumbfs) == 0 && len(o.ExtraBoxes) == 0 && o.PartialCodestreamSize <= 0 && level == 5 {
			_, err = w.Write(csBytes)
			return err
		}
	} else {
		jbrdBytes, err = serializeJBRD(pj.jd, o.BrotliEffort)
		if err != nil {
			return err
		}
	}
	container, err := buildContainer(csBytes, level, nil, 0, nil, outExifs, outXMLs, pj.jumbfs, nil, nil, jbrdBytes, o.ExtraBoxes, o.CompressMeta, o.BrotliEffort, o.PartialCodestreamSize, headerLen)
	if err != nil {
		return err
	}
	_, err = w.Write(container)
	return err
}

// transcodeCMYKJPEG 将4通道CMYK或YCCK JPEG解量化重建像素后无损编码为含Black扩展通道的JXL
// 入参: ctx 控制取消的Context, w JXL输出写入器, pj 已解析的4通道JPEG数据, o JPEG转码选项
// 返回: error 编码或写入错误
func transcodeCMYKJPEG(ctx context.Context, w io.Writer, pj *parsedJPEG, o JPEGTranscodeOptions) error {
	var qVals [4][64]int32
	for c := range 4 {
		tq := pj.jd.compQIdx[c]
		found := false
		for _, qt := range pj.jd.quantTables {
			if qt.index == tq {
				qVals[c] = pj.quantVals[tq]
				found = true
				break
			}
		}
		if !found {
			return formatErrf("jpeg", "missing quantization table %d", tq)
		}
	}
	compFull, err := decodeJPEGComponentsToFullPlanes(ctx, pj, qVals[:], 4, o.Workers, o.Limits, "CMYK JPEG transcode buffers")
	if err != nil {
		return err
	}
	isYCCK := pj.hasAdobeAPP14 && pj.adobeTransform == 2
	nPix := pj.width * pj.height
	bps := uint32(pj.precision)
	if bps == 0 {
		bps = 8
	}
	maxSample := int32((uint32(1) << bps) - 1)
	maxSampleF := float32(maxSample)
	midShift := float64(uint32(1) << (bps - 1))
	extra := []ExtraChannelInfo{{Type: ExtraChannelBlack, BitDepth: BitDepth{BitsPerSample: bps}}}
	r, err := NewRaster(pj.width, pj.height, 3, extra)
	if err != nil {
		return err
	}
	r.BitDepth = BitDepth{BitsPerSample: bps}
	r.IntPlanes = make([][]int32, 4)
	for c := range 4 {
		r.IntPlanes[c] = make([]int32, nPix)
	}
	clampSample := func(v float64) int32 {
		iv := int32(math.Round(v))
		if iv < 0 {
			return 0
		}
		if iv > maxSample {
			return maxSample
		}
		return iv
	}
	if err := runWorkers(ctx, o.Workers, pj.height, func(_ context.Context, y int) error {
		rowStart := y * pj.width
		rowEnd := rowStart + pj.width
		for i := rowStart; i < rowEnd; i++ {
			var c0, c1, c2, c3 int32
			if isYCCK {
				yv := float64(compFull[0][i])
				cb := float64(compFull[1][i]) - midShift
				cr := float64(compFull[2][i]) - midShift
				c0 = clampSample(yv + 1.402*cr)
				c1 = clampSample(yv - 0.34413628620102214*cb - 0.71413628620102214*cr)
				c2 = clampSample(yv + 1.772*cb)
				c3 = clampSample(float64(compFull[3][i]))
			} else {
				c0 = clampSample(float64(compFull[0][i]))
				c1 = clampSample(float64(compFull[1][i]))
				c2 = clampSample(float64(compFull[2][i]))
				c3 = clampSample(float64(compFull[3][i]))
			}
			r.IntPlanes[0][i], r.IntPlanes[1][i], r.IntPlanes[2][i], r.IntPlanes[3][i] = c0, c1, c2, c3
			r.Planes[0][i] = float32(c0) / maxSampleF
			r.Planes[1][i] = float32(c1) / maxSampleF
			r.Planes[2][i] = float32(c2) / maxSampleF
			r.Planes[3][i] = float32(c3) / maxSampleF
		}
		return nil
	}); err != nil {
		return err
	}
	var icc []byte
	if !pj.iccInvalid && pj.iccTotal > 0 {
		var ib bytes.Buffer
		ok := true
		for i := 1; i <= pj.iccTotal; i++ {
			ch, exists := pj.iccChunks[i]
			if !exists {
				ok = false
				break
			}
			ib.Write(ch)
		}
		p := ib.Bytes()
		if ok && len(p) >= 128 && string(p[36:40]) == "acsp" && string(p[16:20]) == "CMYK" {
			icc = p
		}
	}
	if len(icc) == 0 {
		icc = createDefaultCMYKICCProfile()
	}
	orient := OrientationIdentity
	if len(pj.exifs) > 0 {
		orient = parseExifOrientation(pj.exifs[0])
	}
	encOpts := &EncodeOptions{
		Lossless:              true,
		Modular:               true,
		Level:                 10,
		Orientation:           orient,
		ICCProfile:            icc,
		Exifs:                 pj.exifs,
		XML:                   pj.xmls,
		JUMBF:                 pj.jumbfs,
		CompressMeta:          o.CompressMeta,
		BrotliEffort:          o.BrotliEffort,
		ExtraBoxes:            o.ExtraBoxes,
		PartialCodestreamSize: o.PartialCodestreamSize,
		Workers:               o.Workers,
		Limits:                o.Limits,
	}
	if len(pj.exifs) > 0 || len(pj.xmls) > 0 || len(pj.jumbfs) > 0 || len(o.ExtraBoxes) > 0 || o.PartialCodestreamSize > 0 {
		encOpts.Format = FormatContainer
	}
	return EncodeRaster(ctx, w, r, encOpts)
}

// transcodeDecodedJPEG 将含非原生子采样因子的1或3通道JPEG按IDCT重建像素并无损编码为Modular JXL
// 入参: ctx 控制取消的Context, w JXL输出写入器, pj 已解析的JPEG数据, isRGB 源3分量是否直接为RGB而非YCbCr, o JPEG转码选项
// 返回: error 编码或写入错误
func transcodeDecodedJPEG(ctx context.Context, w io.Writer, pj *parsedJPEG, isRGB bool, o JPEGTranscodeOptions) error {
	nc := pj.jd.numComp
	var qVals [3][64]int32
	for c := range nc {
		qVals[c] = pj.quantVals[pj.jd.quantTables[pj.jd.compQIdx[c]].index]
	}
	compFull, err := decodeJPEGComponentsToFullPlanes(ctx, pj, qVals[:nc], nc, o.Workers, o.Limits, "decoded JPEG transcode buffers")
	if err != nil {
		return err
	}
	nPix := pj.width * pj.height
	bps := uint32(pj.precision)
	if bps == 0 {
		bps = 8
	}
	maxSample := int32((uint32(1) << bps) - 1)
	maxSampleF := float32(maxSample)
	midShift := float64(uint32(1) << (bps - 1))
	r, err := NewRaster(pj.width, pj.height, nc, nil)
	if err != nil {
		return err
	}
	r.BitDepth = BitDepth{BitsPerSample: bps}
	r.IntPlanes = make([][]int32, nc)
	for c := range nc {
		r.IntPlanes[c] = make([]int32, nPix)
	}
	clampSample := func(v float64) int32 {
		iv := int32(math.Round(v))
		if iv < 0 {
			return 0
		}
		if iv > maxSample {
			return maxSample
		}
		return iv
	}
	if err := runWorkers(ctx, o.Workers, pj.height, func(_ context.Context, y int) error {
		rowStart := y * pj.width
		rowEnd := rowStart + pj.width
		for i := rowStart; i < rowEnd; i++ {
			if nc == 1 {
				v0 := clampSample(float64(compFull[0][i]))
				r.IntPlanes[0][i] = v0
				r.Planes[0][i] = float32(v0) / maxSampleF
				continue
			}
			var r0, g0, b0 int32
			if isRGB {
				r0 = clampSample(float64(compFull[0][i]))
				g0 = clampSample(float64(compFull[1][i]))
				b0 = clampSample(float64(compFull[2][i]))
			} else {
				yv := float64(compFull[0][i])
				cb := float64(compFull[1][i]) - midShift
				cr := float64(compFull[2][i]) - midShift
				r0 = clampSample(yv + 1.402*cr)
				g0 = clampSample(yv - 0.34413628620102214*cb - 0.71413628620102214*cr)
				b0 = clampSample(yv + 1.772*cb)
			}
			r.IntPlanes[0][i], r.IntPlanes[1][i], r.IntPlanes[2][i] = r0, g0, b0
			r.Planes[0][i] = float32(r0) / maxSampleF
			r.Planes[1][i] = float32(g0) / maxSampleF
			r.Planes[2][i] = float32(b0) / maxSampleF
		}
		return nil
	}); err != nil {
		return err
	}
	var icc []byte
	if !pj.iccInvalid && pj.iccTotal > 0 {
		var ib bytes.Buffer
		ok := true
		for i := 1; i <= pj.iccTotal; i++ {
			ch, exists := pj.iccChunks[i]
			if !exists {
				ok = false
				break
			}
			ib.Write(ch)
		}
		p := ib.Bytes()
		if ok && len(p) >= 128 && string(p[36:40]) == "acsp" {
			cs := string(p[16:20])
			if (nc == 1 && cs == "GRAY") || (nc == 3 && cs == "RGB ") {
				icc = p
			}
		}
	}
	orient := OrientationIdentity
	if len(pj.exifs) > 0 {
		orient = parseExifOrientation(pj.exifs[0])
	}
	encOpts := &EncodeOptions{
		Lossless:              true,
		Modular:               true,
		Orientation:           orient,
		ICCProfile:            icc,
		Exifs:                 pj.exifs,
		XML:                   pj.xmls,
		JUMBF:                 pj.jumbfs,
		CompressMeta:          o.CompressMeta,
		BrotliEffort:          o.BrotliEffort,
		ExtraBoxes:            o.ExtraBoxes,
		PartialCodestreamSize: o.PartialCodestreamSize,
		Workers:               o.Workers,
		Limits:                o.Limits,
	}
	if len(pj.exifs) > 0 || len(pj.xmls) > 0 || len(pj.jumbfs) > 0 || len(o.ExtraBoxes) > 0 || o.PartialCodestreamSize > 0 {
		encOpts.Format = FormatContainer
	}
	return EncodeRaster(ctx, w, r, encOpts)
}

// decodeJPEGComponentsToFullPlanes 对已解析JPEG各分量执行8x8反量化IDCT并按采样因子双线性上采样至整图分辨率
// 入参: ctx 控制取消的Context, pj 已解析的JPEG数据, qVals 各分量8x8量化表切片, nc 分量数量, workers 并行工作线程数, limits 资源上限配置, detail 内存超限提示说明
// 返回: [][]float32 全分辨率各分量像素平面, error 取消或内存超限错误
func decodeJPEGComponentsToFullPlanes(ctx context.Context, pj *parsedJPEG, qVals [][64]int32, nc int, workers int, limits Limits, detail string) ([][]float32, error) {
	maxHS, maxVS := 1, 1
	for c := range nc {
		if pj.hSamp[c] > maxHS {
			maxHS = pj.hSamp[c]
		}
		if pj.vSamp[c] > maxVS {
			maxVS = pj.vSamp[c]
		}
	}
	var totalMem uint64
	nPix64 := uint64(pj.width) * uint64(pj.height)
	for c := range nc {
		if pj.hSamp[c] == maxHS && pj.vSamp[c] == maxVS {
			totalMem += nPix64 * 4
		} else {
			totalMem += uint64(pj.compBlocksW[c]*8)*uint64(pj.compBlocksH[c]*8)*4 + nPix64*4
		}
	}
	totalMem += nPix64 * uint64(nc) * 8
	if err := checkLimitsMemory(limits, totalMem, detail); err != nil {
		return nil, err
	}
	compFull := make([][]float32, nc)
	for c := range nc {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		bw, bh := pj.compBlocksW[c], pj.compBlocksH[c]
		cw, ch := bw*8, bh*8
		sameRes := pj.hSamp[c] == maxHS && pj.vSamp[c] == maxVS
		var dst []float32
		dstW := cw
		if sameRes {
			dst = make([]float32, pj.width*pj.height)
			dstW = pj.width
		} else {
			dst = make([]float32, cw*ch)
		}
		if err := runWorkers(ctx, workers, bh, func(_ context.Context, by int) error {
			var deq, spat [64]float64
			for bx := range bw {
				blk := &pj.compCoeffs[c][by*bw+bx]
				for y := range 8 {
					for x := range 8 {
						deq[x*8+y] = float64(blk[y*8+x]) * float64(qVals[c][x*8+y])
					}
				}
				idct2DInto(deq[:], spat[:], 8, 8, nil)
				maxDY := 8
				maxDX := 8
				if sameRes {
					maxDY = min(8, pj.height-by*8)
					maxDX = min(8, pj.width-bx*8)
					if maxDY <= 0 || maxDX <= 0 {
						continue
					}
				}
				bps := uint32(pj.precision)
				if bps == 0 {
					bps = 8
				}
				levelShift := float64(uint32(1) << (bps - 1))
				maxSampleF := float64((uint32(1) << bps) - 1)
				for dy := range maxDY {
					rowOff := (by*8+dy)*dstW + bx*8
					for dx := range maxDX {
						v := spat[dy*8+dx]/8.0 + levelShift
						if v < 0 {
							v = 0
						} else if v > maxSampleF {
							v = maxSampleF
						}
						dst[rowOff+dx] = float32(v)
					}
				}
			}
			return nil
		}); err != nil {
			return nil, err
		}
		if sameRes {
			compFull[c] = dst
			continue
		}
		full := make([]float32, pj.width*pj.height)
		sxRatio := float64(pj.hSamp[c]) / float64(maxHS)
		syRatio := float64(pj.vSamp[c]) / float64(maxVS)
		srcW := (pj.width*pj.hSamp[c] + maxHS - 1) / maxHS
		srcH := (pj.height*pj.vSamp[c] + maxVS - 1) / maxVS
		if err := runWorkers(ctx, workers, pj.height, func(_ context.Context, y int) error {
			fy := (float64(y)+0.5)*syRatio - 0.5
			if fy < 0 {
				fy = 0
			}
			y0 := int(math.Floor(fy))
			y1 := min(y0+1, srcH-1)
			wy := fy - float64(y0)
			if y0 >= srcH {
				y0 = srcH - 1
				wy = 0
			}
			rowDst := full[y*pj.width : (y+1)*pj.width]
			row0 := dst[y0*cw : (y0+1)*cw]
			row1 := dst[y1*cw : (y1+1)*cw]
			for x := range pj.width {
				fx := (float64(x)+0.5)*sxRatio - 0.5
				if fx < 0 {
					fx = 0
				}
				x0 := int(math.Floor(fx))
				x1 := min(x0+1, srcW-1)
				wx := fx - float64(x0)
				if x0 >= srcW {
					x0 = srcW - 1
					wx = 0
				}
				v0 := float64(row0[x0])*(1-wx) + float64(row0[x1])*wx
				v1 := float64(row1[x0])*(1-wx) + float64(row1[x1])*wx
				rowDst[x] = float32(v0*(1-wy) + v1*wy)
			}
			return nil
		}); err != nil {
			return nil, err
		}
		compFull[c] = full
	}
	return compFull, nil
}

// createDefaultCMYKICCProfile 合成最小合规ICC v2 CMYK配置文件，使无内嵌ICC的CMYK JXL符合标准并兼容主流解码器
// 返回: []byte 合成的CMYK ICC配置字节
func createDefaultCMYKICCProfile() []byte {
	s15 := func(v float64) uint32 { return uint32(int32(math.Round(v * 65536.0))) }
	u1f15 := func(v float64) uint16 {
		x := math.Round(v * 32768.0)
		if x < 0 {
			return 0
		}
		if x > 65535 {
			return 65535
		}
		return uint16(x)
	}
	u16 := func(v float64) uint16 {
		return uint16(math.Round(clamp01(v) * 65535.0))
	}
	descStr := "Default CMYK\x00"
	desc := make([]byte, 8+4+len(descStr)+4+4+2+1+67)
	copy(desc[:4], "desc")
	binary.BigEndian.PutUint32(desc[8:12], uint32(len(descStr)))
	copy(desc[12:12+len(descStr)], descStr)
	cprt := append([]byte("text\x00\x00\x00\x00"), "None\x00"...)
	wtpt := make([]byte, 20)
	copy(wtpt[:4], "XYZ ")
	binary.BigEndian.PutUint32(wtpt[8:12], s15(iccD50WhiteXYZ[0]))
	binary.BigEndian.PutUint32(wtpt[12:16], s15(iccD50WhiteXYZ[1]))
	binary.BigEndian.PutUint32(wtpt[16:20], s15(iccD50WhiteXYZ[2]))
	srgbD50, _ := mat3Inv(xyzD50ToSRGBMat)
	const a2bGrid = 9
	a2bNodes := a2bGrid * a2bGrid * a2bGrid * a2bGrid
	a2b := make([]byte, 52+4*4+a2bNodes*3*2+3*4)
	copy(a2b[:4], "mft2")
	a2b[8], a2b[9], a2b[10] = 4, 3, a2bGrid
	binary.BigEndian.PutUint32(a2b[12:16], 0x00010000)
	binary.BigEndian.PutUint32(a2b[28:32], 0x00010000)
	binary.BigEndian.PutUint32(a2b[44:48], 0x00010000)
	binary.BigEndian.PutUint16(a2b[48:50], 2)
	binary.BigEndian.PutUint16(a2b[50:52], 2)
	pos := 52
	for range 4 {
		binary.BigEndian.PutUint16(a2b[pos:pos+2], 0)
		binary.BigEndian.PutUint16(a2b[pos+2:pos+4], 0xffff)
		pos += 4
	}
	invA2B := 1.0 / float64(a2bGrid-1)
	for ic := range a2bGrid {
		cv := float64(ic) * invA2B
		for im := range a2bGrid {
			mv := float64(im) * invA2B
			for iy := range a2bGrid {
				yv := float64(iy) * invA2B
				for ik := range a2bGrid {
					kv := float64(ik) * invA2B
					rv := srgbToLinear((1.0 - cv) * (1.0 - kv))
					gv := srgbToLinear((1.0 - mv) * (1.0 - kv))
					bv := srgbToLinear((1.0 - yv) * (1.0 - kv))
					x, y, z := mat3Vec(srgbD50, rv, gv, bv)
					binary.BigEndian.PutUint16(a2b[pos:pos+2], u1f15(x))
					binary.BigEndian.PutUint16(a2b[pos+2:pos+4], u1f15(y))
					binary.BigEndian.PutUint16(a2b[pos+4:pos+6], u1f15(z))
					pos += 6
				}
			}
		}
	}
	for range 3 {
		binary.BigEndian.PutUint16(a2b[pos:pos+2], 0)
		binary.BigEndian.PutUint16(a2b[pos+2:pos+4], 0xffff)
		pos += 4
	}
	const b2aInEnt = 256
	const b2aGrid = 9
	b2aNodes := b2aGrid * b2aGrid * b2aGrid
	b2a := make([]byte, 52+3*b2aInEnt*2+b2aNodes*4*2+4*4)
	copy(b2a[:4], "mft2")
	b2a[8], b2a[9], b2a[10] = 3, 4, b2aGrid
	const pcsXYZScale = 65535.0 / 32768.0
	for i := range 9 {
		binary.BigEndian.PutUint32(b2a[12+i*4:16+i*4], s15(xyzD50ToSRGBMat[i]*pcsXYZScale))
	}
	binary.BigEndian.PutUint16(b2a[48:50], b2aInEnt)
	binary.BigEndian.PutUint16(b2a[50:52], 2)
	pos = 52
	for range 3 {
		for i := range b2aInEnt {
			binary.BigEndian.PutUint16(b2a[pos:pos+2], u16(linearToSRGB(float64(i)/float64(b2aInEnt-1))))
			pos += 2
		}
	}
	invB2A := 1.0 / float64(b2aGrid-1)
	for ir := range b2aGrid {
		sr := float64(ir) * invB2A
		for ig := range b2aGrid {
			sg := float64(ig) * invB2A
			for ib := range b2aGrid {
				sb := float64(ib) * invB2A
				kv := 1.0 - max(sr, max(sg, sb))
				var cv, mv, yv float64
				if kv < 1.0-1e-6 {
					inv := 1.0 / (1.0 - kv)
					cv = (1.0 - sr - kv) * inv
					mv = (1.0 - sg - kv) * inv
					yv = (1.0 - sb - kv) * inv
				}
				binary.BigEndian.PutUint16(b2a[pos:pos+2], u16(cv))
				binary.BigEndian.PutUint16(b2a[pos+2:pos+4], u16(mv))
				binary.BigEndian.PutUint16(b2a[pos+4:pos+6], u16(yv))
				binary.BigEndian.PutUint16(b2a[pos+6:pos+8], u16(kv))
				pos += 8
			}
		}
	}
	for range 4 {
		binary.BigEndian.PutUint16(b2a[pos:pos+2], 0)
		binary.BigEndian.PutUint16(b2a[pos+2:pos+4], 0xffff)
		pos += 4
	}
	type iccTag struct {
		sig  string
		data []byte
	}
	tags := []iccTag{
		{"desc", desc},
		{"cprt", cprt},
		{"wtpt", wtpt},
		{"A2B0", a2b},
		{"B2A0", b2a},
	}
	headLen := 132 + len(tags)*12
	out := make([]byte, headLen)
	out[8], out[9] = 0x02, 0x40
	copy(out[12:16], "prtr")
	copy(out[16:20], "CMYK")
	copy(out[20:24], "XYZ ")
	copy(out[36:40], "acsp")
	binary.BigEndian.PutUint32(out[64:68], uint32(IntentRelative))
	binary.BigEndian.PutUint32(out[68:72], s15(iccD50WhiteXYZ[0]))
	binary.BigEndian.PutUint32(out[72:76], s15(iccD50WhiteXYZ[1]))
	binary.BigEndian.PutUint32(out[76:80], s15(iccD50WhiteXYZ[2]))
	binary.BigEndian.PutUint32(out[128:132], uint32(len(tags)))
	for i, tg := range tags {
		for len(out)%4 != 0 {
			out = append(out, 0)
		}
		off := uint32(len(out))
		out = append(out, tg.data...)
		e := 132 + i*12
		copy(out[e:e+4], tg.sig)
		binary.BigEndian.PutUint32(out[e+4:e+8], off)
		binary.BigEndian.PutUint32(out[e+8:e+12], uint32(len(tg.data)))
	}
	binary.BigEndian.PutUint32(out[0:4], uint32(len(out)))
	finalizeICCHeader(out)
	return out
}

// applyJPEGForwardCfL 对3分量4:4:4 JPEG量化交流系数估计并就地减去精确可逆的11位定点CfL预测值
// 入参: vd 待优化的VarDCT帧数据, raw8 原始8x8 JPEG反量化矩阵
func applyJPEGForwardCfL(vd *vardctFrameData, raw8 *rawDequant8x8) {
	const cflFP = 11
	const cflRound = int64(1 << (cflFP - 1))
	cfDiv := int64(vd.corr.colourFactor)
	bw, bh := vd.lfBlocksW[1], vd.lfBlocksH[1]
	qRawY := raw8.mats[1]
	for _, jxlCh := range [2]int{0, 2} {
		qRawC := raw8.mats[jxlCh]
		var scaledQT [64]int64
		for i := range 64 {
			if qRawC[i] > 0 {
				scaledQT[i] = (int64(1) << cflFP) * int64(qRawY[i]) / int64(qRawC[i])
			}
		}
		for cy64 := range vd.corrH {
			byStart, byEnd := cy64*8, min(bh, (cy64+1)*8)
			for cx64 := range vd.corrW {
				bxStart, bxEnd := cx64*8, min(bw, (cx64+1)*8)
				var sumYY, sumCY float64
				for by := byStart; by < byEnd; by++ {
					for bx := bxStart; bx < bxEnd; bx++ {
						bi := by*bw + bx
						acY := vd.blockCoeffs[1][bi]
						acC := vd.blockCoeffs[jxlCh][bi]
						if acY == nil || acC == nil {
							continue
						}
						for pos := 1; pos < 64; pos++ {
							yv := acY[pos]
							if yv == 0 || qRawC[pos] <= 0 {
								continue
							}
							ys := float64(yv) * float64(qRawY[pos]) / float64(qRawC[pos])
							sumYY += ys * ys
							sumCY += float64(acC[pos]) * ys
						}
					}
				}
				if sumYY <= 1e-6 {
					continue
				}
				factor := int32(math.Round((sumCY / sumYY) * float64(cfDiv)))
				if factor < -128 {
					factor = -128
				} else if factor > 127 {
					factor = 127
				}
				if factor == 0 {
					continue
				}
				cIdx := cy64*vd.corrW + cx64
				if jxlCh == 0 {
					vd.xFromY[cIdx] = factor
				} else {
					vd.bFromY[cIdx] = factor
				}
				scale := (int64(factor) << cflFP) / cfDiv
				for by := byStart; by < byEnd; by++ {
					for bx := bxStart; bx < bxEnd; bx++ {
						bi := by*bw + bx
						acY := vd.blockCoeffs[1][bi]
						if acY == nil {
							continue
						}
						acC := vd.blockCoeffs[jxlCh][bi]
						var buf [64]int32
						if acC != nil {
							copy(buf[:], acC)
						}
						anyNZ := false
						for pos := 1; pos < 64; pos++ {
							if acY[pos] != 0 {
								coeffScale := (scaledQT[pos]*scale + cflRound) >> cflFP
								buf[pos] -= int32((int64(acY[pos])*coeffScale + cflRound) >> cflFP)
							}
							if buf[pos] != 0 {
								anyNZ = true
							}
						}
						if anyNZ {
							if acC == nil {
								acC = make([]int32, 64)
								vd.blockCoeffs[jxlCh][bi] = acC
							}
							copy(acC, buf[:])
						} else {
							vd.blockCoeffs[jxlCh][bi] = nil
						}
					}
				}
			}
		}
	}
}

// parseJBRD 解析jbrd盒原始字节流并解压其携带的JPEG元数据载荷
// 入参: raw jbrd盒原始字节数据, limits 资源与内存上限配置
// 返回: *jbrdData 解析后的JPEG重建数据结构, error 解析、限额或解压错误
func parseJBRD(raw []byte, limits Limits) (*jbrdData, error) {
	br := newBitReader(raw)
	jd := &jbrdData{}
	var err error
	jd.isGrey, err = br.readBool()
	if err != nil {
		return nil, err
	}
	var numApp, numCom, numScans, numInter int
	for {
		v, err := br.readBits(6)
		if err != nil {
			return nil, err
		}
		m := uint8(0xC0 + v)
		jd.markers = append(jd.markers, m)
		switch {
		case m >= 0xE0 && m <= 0xEF:
			numApp++
		case m == 0xFE:
			numCom++
		case m == 0xDA:
			numScans++
		case m == 0xFF:
			numInter++
		case m == 0xDD:
			jd.hasDRI = true
		}
		if m == 0xD9 {
			break
		}
		if len(jd.markers) > 16384 {
			return nil, formatErr("jbrd", "too many markers")
		}
	}
	if err := checkLimitsMemory(limits, uint64(len(jd.markers))*16, "jbrd markers"); err != nil {
		return nil, err
	}
	jd.appMarkers = make([]jbrdAppMarker, numApp)
	for i := range numApp {
		t, err := br.readU32(0, 0, 1, 0, 2, 1, 4, 2)
		if err != nil {
			return nil, err
		}
		l, err := br.readBits(16)
		if err != nil {
			return nil, err
		}
		amLen := uint32(l) + 1
		switch t {
		case 0:
			if amLen < 3 {
				return nil, formatErr("jbrd", "APP marker length too short")
			}
		case 1:
			if amLen < 17 {
				return nil, formatErr("jbrd", "ICC APP2 marker length too short")
			}
		case 2:
			if amLen < 9 {
				return nil, formatErr("jbrd", "Exif APP1 marker length too short")
			}
		case 3:
			if amLen < 32 {
				return nil, formatErr("jbrd", "XMP APP1 marker length too short")
			}
		default:
			return nil, formatErrf("jbrd", "unsupported app marker type %d", t)
		}
		jd.appMarkers[i] = jbrdAppMarker{typ: t, length: amLen}
	}
	jd.comLengths = make([]uint32, numCom)
	for i := range numCom {
		l, err := br.readBits(16)
		if err != nil {
			return nil, err
		}
		cl := uint32(l) + 1
		if cl < 3 {
			return nil, formatErr("jbrd", "COM marker length too short")
		}
		jd.comLengths[i] = cl
	}
	nqtVal, err := br.readBits(2)
	if err != nil {
		return nil, err
	}
	numQT := int(nqtVal) + 1
	jd.quantTables = make([]jbrdQuantTable, numQT)
	for i := range numQT {
		prec, err := br.readBits(1)
		if err != nil {
			return nil, err
		}
		idx, err := br.readBits(2)
		if err != nil {
			return nil, err
		}
		last, err := br.readBool()
		if err != nil {
			return nil, err
		}
		jd.quantTables[i] = jbrdQuantTable{precision: uint8(prec), index: uint8(idx), isLast: last}
	}
	ctVal, err := br.readBits(2)
	if err != nil {
		return nil, err
	}
	jd.compType = uint8(ctVal)
	switch jd.compType {
	case 0:
		jd.numComp = 1
		jd.compIDs = []uint8{1}
	case 1:
		jd.numComp = 3
		jd.compIDs = []uint8{1, 2, 3}
	case 2:
		jd.numComp = 3
		jd.compIDs = []uint8{'R', 'G', 'B'}
	case 3:
		ncVal, err := br.readBits(2)
		if err != nil {
			return nil, err
		}
		jd.numComp = int(ncVal) + 1
		jd.compIDs = make([]uint8, jd.numComp)
		for i := range jd.numComp {
			cid, err := br.readBits(8)
			if err != nil {
				return nil, err
			}
			jd.compIDs[i] = uint8(cid)
		}
	}
	if jd.numComp != 1 && jd.numComp != 3 {
		return nil, unsupportedErr("jbrd", "only 1 or 3 component JPEG reconstruction is supported")
	}
	jd.compQIdx = make([]uint8, jd.numComp)
	for i := range jd.numComp {
		qi, err := br.readBits(2)
		if err != nil {
			return nil, err
		}
		if int(qi) >= numQT {
			return nil, formatErr("jbrd", "component quant table index out of range")
		}
		jd.compQIdx[i] = uint8(qi)
	}
	numHuff, err := br.readU32(4, 0, 2, 3, 10, 4, 26, 6)
	if err != nil {
		return nil, err
	}
	if err := checkLimitsMemory(limits, uint64(numHuff)*1024, "jbrd huffman tables"); err != nil {
		return nil, err
	}
	jd.huffCodes = make([]jbrdHuffmanCode, numHuff)
	for i := range numHuff {
		isAC, err := br.readBool()
		if err != nil {
			return nil, err
		}
		id, err := br.readBits(2)
		if err != nil {
			return nil, err
		}
		isLast, err := br.readBool()
		if err != nil {
			return nil, err
		}
		var hc jbrdHuffmanCode
		hc.isAC = isAC
		hc.id = uint8(id)
		hc.isLast = isLast
		var sum uint32
		for j := range 17 {
			c, err := br.readU32(0, 0, 1, 0, 2, 3, 0, 8)
			if err != nil {
				return nil, err
			}
			hc.counts[j] = c
			sum += c
		}
		if hc.counts[0] != 0 || sum > 257 || (sum == 0 && !hc.isLast) {
			return nil, formatErr("jbrd", "invalid huffman symbol counts")
		}
		if sum == 0 {
			jd.huffCodes[i] = hc
			continue
		}
		var codeSpace uint32
		for l := 1; l <= 16; l++ {
			codeSpace = (codeSpace << 1) + hc.counts[l]
			if codeSpace > uint32(1)<<l {
				return nil, formatErr("jbrd", "oversubscribed huffman code lengths")
			}
		}
		hc.values = make([]uint32, sum)
		var seen [256]bool
		for j := range sum {
			v, err := br.readU32(0, 2, 4, 2, 8, 4, 1, 8)
			if err != nil {
				return nil, err
			}
			if j == sum-1 {
				if v != 256 {
					return nil, formatErr("jbrd", "missing huffman sentinel symbol 256")
				}
			} else {
				if v >= 256 || seen[v] {
					return nil, formatErr("jbrd", "invalid or duplicate huffman symbol")
				}
				seen[v] = true
			}
			hc.values[j] = v
		}
		jd.huffCodes[i] = hc
	}
	jd.scans = make([]jbrdScanInfo, numScans)
	for i := range numScans {
		nc, err := br.readBits(2)
		if err != nil {
			return nil, err
		}
		ss, err := br.readBits(6)
		if err != nil {
			return nil, err
		}
		se, err := br.readBits(6)
		if err != nil {
			return nil, err
		}
		al, err := br.readBits(4)
		if err != nil {
			return nil, err
		}
		ah, err := br.readBits(4)
		if err != nil {
			return nil, err
		}
		if ss > se || se >= 64 || al > 13 || ah > 13 || (ss > 0 && nc != 0) {
			return nil, formatErr("jbrd", "invalid scan spectral selection")
		}
		si := jbrdScanInfo{
			numComps:   uint8(nc) + 1,
			ss:         uint8(ss),
			se:         uint8(se),
			al:         uint8(al),
			ah:         uint8(ah),
			components: make([]jbrdScanComp, int(nc)+1),
		}
		for j := range int(si.numComps) {
			ci, err := br.readBits(2)
			if err != nil {
				return nil, err
			}
			if int(ci) >= jd.numComp {
				return nil, formatErr("jbrd", "scan component index out of range")
			}
			ai, err := br.readBits(2)
			if err != nil {
				return nil, err
			}
			di, err := br.readBits(2)
			if err != nil {
				return nil, err
			}
			si.components[j] = jbrdScanComp{
				compIdx:  uint8(ci),
				acTblIdx: uint8(ai),
				dcTblIdx: uint8(di),
			}
		}
		si.lastNeededPass, err = br.readU32(0, 0, 1, 0, 2, 0, 3, 3)
		if err != nil {
			return nil, err
		}
		jd.scans[i] = si
	}
	if jd.hasDRI {
		ri, err := br.readBits(16)
		if err != nil {
			return nil, err
		}
		jd.restartInterval = uint16(ri)
	}
	jd.scanMore = make([]jbrdScanMoreInfo, numScans)
	var scanMoreMem uint64
	for i := range numScans {
		nrp, err := br.readU32(0, 0, 1, 2, 4, 4, 20, 16)
		if err != nil {
			return nil, err
		}
		scanMoreMem += uint64(nrp) * 4
		if err := checkLimitsMemory(limits, scanMoreMem, "jbrd scan metadata"); err != nil {
			return nil, err
		}
		rp := make([]uint32, 0, min(nrp, 1024))
		lastRP := int64(-1)
		for range nrp {
			d, err := br.readU32(0, 0, 1, 3, 9, 5, 41, 28)
			if err != nil {
				return nil, err
			}
			next := lastRP + 1 + int64(d)
			if next > 0xffffffff {
				return nil, formatErr("jbrd", "reset point index overflow")
			}
			rp = append(rp, uint32(next))
			lastRP = next
		}
		nez, err := br.readU32(0, 0, 1, 2, 4, 4, 20, 16)
		if err != nil {
			return nil, err
		}
		scanMoreMem += uint64(nez) * 8
		if err := checkLimitsMemory(limits, scanMoreMem, "jbrd scan metadata"); err != nil {
			return nil, err
		}
		ezr := make([]jbrdExtraZeroRun, 0, min(nez, 1024))
		lastEZ := int64(-1)
		for range nez {
			nr, err := br.readU32(1, 0, 2, 2, 5, 4, 20, 8)
			if err != nil {
				return nil, err
			}
			if nr > 4 {
				return nil, formatErr("jbrd", "extra zero runs exceed 4")
			}
			d, err := br.readU32(0, 0, 1, 3, 9, 5, 41, 28)
			if err != nil {
				return nil, err
			}
			next := lastEZ + 1 + int64(d)
			if next > 3<<26 {
				return nil, formatErr("jbrd", "extra zero run block index overflow")
			}
			ezr = append(ezr, jbrdExtraZeroRun{numRuns: nr, blockIdx: uint32(next)})
			lastEZ = next
		}
		jd.scanMore[i] = jbrdScanMoreInfo{resetPoints: rp, extraZeroRuns: ezr}
	}
	jd.intermarkerLens = make([]uint32, numInter)
	for i := range numInter {
		l, err := br.readBits(16)
		if err != nil {
			return nil, err
		}
		jd.intermarkerLens[i] = uint32(l)
	}
	jd.tailDataLen, err = br.readU32(0, 0, 1, 8, 257, 16, 65793, 22)
	if err != nil {
		return nil, err
	}
	jd.hasPadding, err = br.readBool()
	if err != nil {
		return nil, err
	}
	if jd.hasPadding {
		nbitVal, err := br.readBits(24)
		if err != nil {
			return nil, err
		}
		remBits := uint64(len(raw))*8 - uint64(br.bitPos())
		if nbitVal > remBits {
			return nil, formatErr("jbrd", "padding bits exceed jbrd length")
		}
		if err := checkLimitsMemory(limits, nbitVal, "jbrd padding bits"); err != nil {
			return nil, err
		}
		nbit := int(nbitVal)
		jd.paddingBits = make([]bool, nbit)
		for i := range nbit {
			b, err := br.readBool()
			if err != nil {
				return nil, err
			}
			jd.paddingBits[i] = b
		}
	}
	if err := br.zeroPadToByte(); err != nil {
		return nil, err
	}
	rem := raw[br.byteOffset():]
	var totalNeed uint64
	addNeed := func(v uint64) error {
		sum, carry := bits.Add64(totalNeed, v, 0)
		if carry != 0 {
			return formatErr("jbrd", "jbrd payload size overflow")
		}
		totalNeed = sum
		return nil
	}
	for _, am := range jd.appMarkers {
		if am.typ == 0 {
			if err := addNeed(uint64(am.length)); err != nil {
				return nil, err
			}
		}
	}
	for _, cl := range jd.comLengths {
		if err := addNeed(uint64(cl)); err != nil {
			return nil, err
		}
	}
	for _, il := range jd.intermarkerLens {
		if err := addNeed(uint64(il)); err != nil {
			return nil, err
		}
	}
	if err := addNeed(uint64(jd.tailDataLen)); err != nil {
		return nil, err
	}
	if err := checkLimitsMemory(limits, totalNeed, "jbrd metadata"); err != nil {
		return nil, err
	}
	var blob []byte
	if totalNeed > 0 || len(rem) > 0 {
		blob, err = brotliDecompress(rem, limits)
		if err != nil {
			return nil, err
		}
	}
	if uint64(len(blob)) != totalNeed {
		return nil, formatErr("jbrd", "decompressed data length mismatch")
	}
	off := 0
	for _, am := range jd.appMarkers {
		if am.typ == 0 {
			l := int(am.length)
			seg := blob[off : off+l]
			if l < 3 || int(binary.BigEndian.Uint16(seg[1:3]))+1 != l {
				return nil, formatErr("jbrd", "invalid APP marker segment length in jbrd payload")
			}
			jd.appData = append(jd.appData, seg)
			off += l
		}
	}
	for _, cl := range jd.comLengths {
		l := int(cl)
		seg := blob[off : off+l]
		if l < 3 || int(binary.BigEndian.Uint16(seg[1:3]))+1 != l {
			return nil, formatErr("jbrd", "invalid COM marker segment length in jbrd payload")
		}
		jd.comData = append(jd.comData, seg)
		off += l
	}
	for _, il := range jd.intermarkerLens {
		l := int(il)
		jd.intermarkerData = append(jd.intermarkerData, blob[off:off+l])
		off += l
	}
	if jd.tailDataLen > 0 {
		l := int(jd.tailDataLen)
		jd.tailData = blob[off : off+l]
	}
	return jd, nil
}

// serializeJBRD 将JPEG重建元数据编码并Brotli压缩载荷序列化为jbrd盒字节流
// 入参: jd 待序列化的JPEG重建数据结构, brotliEffort Brotli压缩等级（0使用默认等级）
// 返回: []byte 序列化后的jbrd盒字节切片, error 编码或压缩错误
func serializeJBRD(jd *jbrdData, brotliEffort int) ([]byte, error) {
	if len(jd.quantTables) < 1 || len(jd.quantTables) > 3 {
		return nil, unsupportedErr("jbrd", "jbrd supports 1 to 3 quantization tables")
	}
	if uint64(jd.tailDataLen) > 65793+(1<<22)-1 || uint64(len(jd.tailData)) > 65793+(1<<22)-1 {
		return nil, unsupportedErr("jbrd", "JPEG tail data exceeds jbrd limit")
	}
	bw := newBitWriter(512)
	bw.writeBool(jd.isGrey)
	for _, m := range jd.markers {
		if m < 0xC0 {
			return nil, formatErrf("jbrd", "invalid marker 0x%02x", m)
		}
		bw.writeBits(uint64(m-0xC0), 6)
	}
	for _, am := range jd.appMarkers {
		if err := bw.writeU32(am.typ, 0, 0, 1, 0, 2, 1, 4, 2); err != nil {
			return nil, err
		}
		bw.writeBits(uint64(am.length-1), 16)
	}
	for _, cl := range jd.comLengths {
		bw.writeBits(uint64(cl-1), 16)
	}
	bw.writeBits(uint64(len(jd.quantTables)-1), 2)
	for _, qt := range jd.quantTables {
		bw.writeBits(uint64(qt.precision), 1)
		bw.writeBits(uint64(qt.index), 2)
		bw.writeBool(qt.isLast)
	}
	bw.writeBits(uint64(jd.compType), 2)
	if jd.compType == 3 {
		bw.writeBits(uint64(jd.numComp-1), 2)
		for _, cid := range jd.compIDs {
			bw.writeBits(uint64(cid), 8)
		}
	}
	for _, qi := range jd.compQIdx {
		bw.writeBits(uint64(qi), 2)
	}
	if err := bw.writeU32(uint32(len(jd.huffCodes)), 4, 0, 2, 3, 10, 4, 26, 6); err != nil {
		return nil, err
	}
	for _, hc := range jd.huffCodes {
		bw.writeBool(hc.isAC)
		bw.writeBits(uint64(hc.id), 2)
		bw.writeBool(hc.isLast)
		for j := range 17 {
			if err := bw.writeU32(hc.counts[j], 0, 0, 1, 0, 2, 3, 0, 8); err != nil {
				return nil, err
			}
		}
		for _, v := range hc.values {
			if err := bw.writeU32(v, 0, 2, 4, 2, 8, 4, 1, 8); err != nil {
				return nil, err
			}
		}
	}
	for _, si := range jd.scans {
		bw.writeBits(uint64(si.numComps-1), 2)
		bw.writeBits(uint64(si.ss), 6)
		bw.writeBits(uint64(si.se), 6)
		bw.writeBits(uint64(si.al), 4)
		bw.writeBits(uint64(si.ah), 4)
		for _, c := range si.components {
			bw.writeBits(uint64(c.compIdx), 2)
			bw.writeBits(uint64(c.acTblIdx), 2)
			bw.writeBits(uint64(c.dcTblIdx), 2)
		}
		if err := bw.writeU32(si.lastNeededPass, 0, 0, 1, 0, 2, 0, 3, 3); err != nil {
			return nil, err
		}
	}
	if jd.hasDRI {
		bw.writeBits(uint64(jd.restartInterval), 16)
	}
	for _, sm := range jd.scanMore {
		if err := bw.writeU32(uint32(len(sm.resetPoints)), 0, 0, 1, 2, 4, 4, 20, 16); err != nil {
			return nil, err
		}
		lastRP := int64(-1)
		for _, rp := range sm.resetPoints {
			delta := int64(rp) - (lastRP + 1)
			if delta < 0 {
				return nil, formatErr("jbrd", "non-increasing reset point index")
			}
			if err := bw.writeU32(uint32(delta), 0, 0, 1, 3, 9, 5, 41, 28); err != nil {
				return nil, err
			}
			lastRP = int64(rp)
		}
		if err := bw.writeU32(uint32(len(sm.extraZeroRuns)), 0, 0, 1, 2, 4, 4, 20, 16); err != nil {
			return nil, err
		}
		lastEZ := int64(-1)
		for _, ezr := range sm.extraZeroRuns {
			if err := bw.writeU32(ezr.numRuns, 1, 0, 2, 2, 5, 4, 20, 8); err != nil {
				return nil, err
			}
			delta := int64(ezr.blockIdx) - (lastEZ + 1)
			if delta < 0 {
				return nil, formatErr("jbrd", "non-increasing extra zero run block index")
			}
			if err := bw.writeU32(uint32(delta), 0, 0, 1, 3, 9, 5, 41, 28); err != nil {
				return nil, err
			}
			lastEZ = int64(ezr.blockIdx)
		}
	}
	for _, il := range jd.intermarkerLens {
		bw.writeBits(uint64(il), 16)
	}
	if err := bw.writeU32(jd.tailDataLen, 0, 0, 1, 8, 257, 16, 65793, 22); err != nil {
		return nil, err
	}
	bw.writeBool(jd.hasPadding)
	if jd.hasPadding {
		if len(jd.paddingBits) > (1<<24)-1 {
			return nil, formatErr("jbrd", "padding bits count exceeds 24-bit limit")
		}
		bw.writeBits(uint64(len(jd.paddingBits)), 24)
		for _, b := range jd.paddingBits {
			bw.writeBool(b)
		}
	}
	bw.zeroPadToByte()
	var rawBlob bytes.Buffer
	for _, d := range jd.appData {
		rawBlob.Write(d)
	}
	for _, d := range jd.comData {
		rawBlob.Write(d)
	}
	for _, d := range jd.intermarkerData {
		rawBlob.Write(d)
	}
	rawBlob.Write(jd.tailData)
	lvl := brotliEffort
	if lvl <= 0 {
		lvl = brotli.DefaultCompression
	}
	comp, err := brotliCompress(rawBlob.Bytes(), lvl)
	if err != nil {
		return nil, err
	}
	out := bw.bytes()
	out = append(out, comp...)
	return out, nil
}

// buildJPEGHuffEnc 根据jbrd哈夫曼表定义构建JPEG规范哈夫曼编码查找表
// 入参: hc jbrd盒中的哈夫曼表定义
// 返回: jpegHuffEncTable 构建完成的哈夫曼编码表
func buildJPEGHuffEnc(hc jbrdHuffmanCode) jpegHuffEncTable {
	var t jpegHuffEncTable
	var counts [17]uint32
	copy(counts[:], hc.counts[:])
	lastNZ := -1
	for i := 1; i <= 16; i++ {
		if counts[i] > 0 {
			lastNZ = i
		}
	}
	if lastNZ > 0 {
		counts[lastNZ]--
	}
	var code uint32
	vIdx := 0
	for l := 1; l <= 16; l++ {
		for range counts[l] {
			if vIdx < len(hc.values) {
				sym := hc.values[vIdx]
				if sym < 256 {
					t.codes[sym] = uint16(code)
					t.lens[sym] = uint8(l)
				}
			}
			vIdx++
			code++
		}
		code <<= 1
	}
	return t
}

// jpegCategory 计算JPEG系数绝对值对应的幅值类别位宽
// 入参: v 有符号系数差值或交流系数值
// 返回: int 对应的JPEG幅值类别（0表示零值）
func jpegCategory(v int32) int {
	if v == 0 {
		return 0
	}
	if v < 0 {
		v = -v
	}
	return bits.Len32(uint32(v))
}

// jpegEncodeAmp 将JPEG有符号系数按指定幅值类别编码为无符号附加比特
// 入参: v 有符号系数值, cat 对应的幅值类别位宽
// 返回: uint32 编码后的无符号附加比特值
func jpegEncodeAmp(v int32, cat int) uint32 {
	if v >= 0 {
		return uint32(v)
	}
	return uint32(v + (1 << cat) - 1)
}

// decodeCodestreamForJPEG 解码JXL码流中的VarDCT帧量化系数以供JPEG无损重建
// 入参: ctx 控制取消的Context, data 帧起始处起的码流字节, hdr 已解析的码流头, level 容器声明的JXL档次（5或10）, opts 解码选项
// 返回: *frameHeader 解析出的主帧头, *vardctFrameData 保留量化系数的VarDCT帧数据, error 解码错误
func decodeCodestreamForJPEG(ctx context.Context, data []byte, hdr *codestreamHeader, level uint8, opts DecodeOptions) (*frameHeader, *vardctFrameData, error) {
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}
	lvl := level
	if lvl == 0 {
		lvl = 5
	}
	br := newBitReader(data)
	if hdr.havePreview {
		if _, err := skipPreviewFrameCtx(ctx, br, hdr, lvl, DecodeOptions{Limits: opts.Limits, StrictLevel: opts.StrictLevel}); err != nil {
			return nil, nil, err
		}
	}
	fh, err := readFrameHeader(br, hdr, false)
	if err != nil {
		return nil, nil, err
	}
	if opts.StrictLevel {
		var invisPix uint64
		if err := validateStrictFrameLevel(hdr, fh, lvl, &invisPix); err != nil {
			return nil, nil, err
		}
	}
	if fh.encoding != EncodingVarDCT || hdr.xybEncoded {
		return nil, nil, formatErr("jbrd", "JPEG reconstruction requires non-XYB VarDCT frame")
	}
	if hdr.haveAnimation || len(hdr.extraChannels) > 0 {
		return nil, nil, formatErr("jbrd", "JPEG reconstruction forbids animation and extra channels")
	}
	if fh.frameType != FrameRegular || !fh.isLast || fh.haveCrop || fh.upsampling != 1 || fh.flags&^FlagSkipAdaptiveLFSmoothing != 0 || fh.restoration.Gaborish || fh.restoration.EPFIters != 0 {
		return nil, nil, formatErr("jbrd", "invalid frame header for JPEG reconstruction")
	}
	numGroups, numLFGroups, numSections, err := checkFrameLimits(opts.Limits, hdr, fh)
	if err != nil {
		return nil, nil, err
	}
	toc, err := readFrameTOCExCtx(ctx, br, numSections, false, opts.Limits)
	if err != nil {
		return nil, nil, err
	}
	payload, err := br.readBytesAligned(int(toc.totalLen))
	if err != nil {
		return nil, nil, err
	}
	sectionReader := func(secIdx int) *bitReader {
		off := toc.offsets[secIdx]
		sz := uint64(toc.sizes[secIdx])
		return newBitReader(payload[off : off+sz])
	}
	singleSection := numSections == 1
	var sharedBR *bitReader
	if singleSection {
		sharedBR = sectionReader(0)
	}
	getBR := func(secIdx int) *bitReader {
		if singleSection {
			return sharedBR
		}
		return sectionReader(secIdx)
	}
	lfGlobalBR := getBR(0)
	lfDequant, err := readLFChannelDequant(lfGlobalBR)
	if err != nil {
		return nil, nil, err
	}
	q, err := readQuantizer(lfGlobalBR)
	if err != nil {
		return nil, nil, err
	}
	bctx, err := readBlockCtxMap(lfGlobalBR)
	if err != nil {
		return nil, nil, err
	}
	corr, err := readLFChannelCorr(lfGlobalBR)
	if err != nil {
		return nil, nil, err
	}
	hasGlobalTree, err := lfGlobalBR.readBool()
	if err != nil {
		return nil, nil, err
	}
	var globalTree *maTree
	if hasGlobalTree {
		codedW, codedH := fh.codedSize()
		numCh := uint64(3 + len(hdr.extraChannels))
		maxNodes := min(uint64(1<<22), max(uint64(1024), uint64(codedW)*uint64(codedH)*numCh/16+1024))
		effLim := normalizeLimits(opts.Limits)
		if limitActive(effLim.MaxMemoryBytes) {
			maxNodes = min(maxNodes, max(uint64(64), effLim.MaxMemoryBytes/32))
		}
		globalTree, err = decodeMATreeCtx(ctx, lfGlobalBR, int(maxNodes), opts.Limits)
		if err != nil {
			return nil, nil, err
		}
		defer globalTree.release()
	}
	gmod := initGlobalModularImage(hdr, fh)
	if err := decodeModularSubstreamCtx(ctx, lfGlobalBR, gmod, globalTree, 0, fh.groupDim(), false, opts.Limits); err != nil {
		return nil, nil, err
	}
	vd := initVarDCTFrameData(fh, lfDequant, q, bctx, corr)
	if singleSection {
		if err := decodeVarDCTLFGroupCtx(ctx, sharedBR, vd, gmod, globalTree, fh, 0, numLFGroups, opts.Limits); err != nil {
			vd.release()
			return nil, nil, err
		}
		if err := readVarDCTHFGlobal(ctx, sharedBR, vd, globalTree, fh, numGroups, numLFGroups, opts.Limits); err != nil {
			vd.release()
			return nil, nil, err
		}
		if err := decodeVarDCTPassGroup(sharedBR, vd, fh, 0, 0); err != nil {
			vd.release()
			return nil, nil, err
		}
	} else {
		for lfg := range numLFGroups {
			if err := ctx.Err(); err != nil {
				vd.release()
				return nil, nil, err
			}
			lbr := getBR(1 + lfg)
			if err := decodeVarDCTLFGroupCtx(ctx, lbr, vd, gmod, globalTree, fh, lfg, numLFGroups, opts.Limits); err != nil {
				vd.release()
				return nil, nil, err
			}
		}
		if err := readVarDCTHFGlobal(ctx, getBR(1+numLFGroups), vd, globalTree, fh, numGroups, numLFGroups, opts.Limits); err != nil {
			vd.release()
			return nil, nil, err
		}
		for p := range int(fh.passes.NumPasses) {
			if err := ctx.Err(); err != nil {
				vd.release()
				return nil, nil, err
			}
			passBase := 2 + numLFGroups + p*numGroups
			if err := runWorkers(ctx, opts.Workers, numGroups, func(_ context.Context, g int) error {
				pbr := getBR(passBase + g)
				return decodeVarDCTPassGroup(pbr, vd, fh, p, g)
			}); err != nil {
				vd.release()
				return nil, nil, err
			}
		}
	}
	if !vd.dequant.hasRaw {
		return nil, nil, formatErr("jbrd", "missing RAW dequantization matrices")
	}
	if vd.quantizer.globalScale != 65536 || vd.quantizer.quantLF != 1 || vd.lfExtraPrec != 0 {
		return nil, nil, formatErr("jbrd", "JPEG reconstruction requires unit quantizer and zero LF precision shift")
	}
	if fh.xQMScale != 2 || fh.bQMScale != 2 {
		return nil, nil, formatErr("jbrd", "JPEG reconstruction requires unit QM scales")
	}
	for _, meta := range vd.blockMeta {
		if meta.isStart && (meta.dctType != dct8x8 || meta.hfMul != 1) {
			return nil, nil, formatErr("jbrd", "JPEG reconstruction requires unit 8x8 DCT blocks")
		}
	}
	return fh, vd, nil
}

// jpegCompToJXLChan 将JPEG分量索引映射为对应的JXL内部通道索引
// 入参: compIdx JPEG分量索引, numComp JPEG总分量数, doYCbCr 是否采用YCbCr编码
// 返回: int 对应的JXL内部通道索引
func jpegCompToJXLChan(compIdx int, numComp int, doYCbCr bool) int {
	if numComp == 1 {
		return 1
	}
	if doYCbCr {
		switch compIdx {
		case 0:
			return 1
		case 1:
			return 0
		default:
			return 2
		}
	}
	return compIdx
}

// jpegSamplingFactors 根据JXL帧头的JPEG上采样配置推算指定JPEG分量的水平与垂直采样因子
// 入参: fh JXL帧头, compIdx JPEG分量索引, numComp JPEG总分量数
// 返回: int 水平采样因子, int 垂直采样因子
func jpegSamplingFactors(fh *frameHeader, compIdx int, numComp int) (int, int) {
	if !fh.doYCbCr {
		return 1, 1
	}
	jxlCh := jpegCompToJXLChan(compIdx, numComp, fh.doYCbCr)
	switch fh.jpegUpsampling[jxlCh] {
	case 1:
		return 2, 2
	case 2:
		return 2, 1
	case 3:
		return 1, 2
	default:
		return 1, 1
	}
}

// reconstructJPEGBytes 结合jbrd盒与JXL码流量化系数比特级无损重建原始JPEG字节流
// 入参: ctx 控制取消的Context, pc 已解析的JXL容器, hdr 已解析的码流头, framesStart 帧数据在码流中的起始偏移, opts 解码选项
// 返回: []byte 重建得到的原始JPEG字节流, error 重建或解码错误
func reconstructJPEGBytes(ctx context.Context, pc *parsedContainer, hdr *codestreamHeader, framesStart int, opts DecodeOptions) ([]byte, error) {
	if len(pc.jbrd) == 0 {
		return nil, formatErr("jbrd", "container does not contain jbrd box")
	}
	jd, err := parseJBRD(pc.jbrd, opts.Limits)
	if err != nil {
		return nil, err
	}
	cs, err := ensureCodestream(ctx, pc, opts.Limits)
	if err != nil {
		return nil, err
	}
	if framesStart < 0 || framesStart > len(cs) {
		return nil, formatErr("jbrd", "invalid codestream frame start offset")
	}
	fh, vd, err := decodeCodestreamForJPEG(ctx, cs[framesStart:], hdr, pc.level, opts)
	if err != nil {
		return nil, err
	}
	if hdr.width == 0 || hdr.height == 0 || hdr.width > 65535 || hdr.height > 65535 {
		return nil, formatErr("jbrd", "image dimensions exceed JPEG 16-bit SOF limit")
	}
	numComp := jd.numComp
	if jd.isGrey != (numComp == 1) || (hdr.colorChannels() == 1) != jd.isGrey {
		return nil, formatErr("jbrd", "jbrd grayscale flag conflicts with codestream color channels")
	}
	hSamp := make([]int, numComp)
	vSamp := make([]int, numComp)
	maxHS, maxVS := 1, 1
	for c := range numComp {
		hSamp[c], vSamp[c] = jpegSamplingFactors(fh, c, numComp)
		if hSamp[c] > maxHS {
			maxHS = hSamp[c]
		}
		if vSamp[c] > maxVS {
			maxVS = vSamp[c]
		}
	}
	mcuCols := (int(hdr.width) + 8*maxHS - 1) / (8 * maxHS)
	mcuRows := (int(hdr.height) + 8*maxVS - 1) / (8 * maxVS)
	compBlocksW := make([]int, numComp)
	compBlocksH := make([]int, numComp)
	compCoeffs := make([][][64]int32, numComp)
	compQRaw := make([][64]int32, numComp)
	var coeffMem uint64
	for c := range numComp {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		jxlCh := jpegCompToJXLChan(c, numComp, fh.doYCbCr)
		compQRaw[c] = vd.dequant.rawMats[jxlCh]
		dcQF := compQRaw[c][0]
		var dcOffset int32
		if !fh.doYCbCr && dcQF > 0 {
			dcOffset = 1024 / dcQF
		}
		bw := vd.lfBlocksW[jxlCh]
		bh := vd.lfBlocksH[jxlCh]
		compBlocksW[c] = bw
		compBlocksH[c] = bh
		hiBlk, blkBytes := bits.Mul64(uint64(bw)*uint64(bh), 256)
		nextMem, carry := bits.Add64(coeffMem, blkBytes, 0)
		if hiBlk != 0 || carry != 0 {
			nextMem = math.MaxUint64
		}
		coeffMem = nextMem
		if err := checkLimitsMemory(opts.Limits, coeffMem, "JPEG reconstruction coefficients"); err != nil {
			return nil, err
		}
		blks := make([][64]int32, bw*bh)
		useCfL := numComp == 3 && (jxlCh == 0 || jxlCh == 2) && vd.chanHShift[jxlCh] == vd.chanHShift[1] && vd.chanVShift[jxlCh] == vd.chanVShift[1]
		const cflFP = 11
		const cflRound = int64(1 << (cflFP - 1))
		qRawY := vd.dequant.rawMats[1]
		var scaledQT [64]int64
		var baseCorr float64
		var lfCorr float64
		cfDiv := int64(vd.corr.colourFactor)
		if useCfL {
			if jxlCh == 0 {
				baseCorr = float64(vd.corr.baseCorrX)
				lfCorr = baseCorr + float64(int(vd.corr.xFactorLF)-128)/float64(cfDiv)
			} else {
				baseCorr = float64(vd.corr.baseCorrB)
				lfCorr = baseCorr + float64(int(vd.corr.bFactorLF)-128)/float64(cfDiv)
			}
			for i := range 64 {
				if compQRaw[c][i] > 0 {
					scaledQT[i] = (int64(1) << cflFP) * int64(qRawY[i]) / int64(compQRaw[c][i])
				}
			}
		}
		for by := range bh {
			for bx := range bw {
				bi := by*bw + bx
				dcVal := vd.lfQuant[jxlCh][bi] - dcOffset
				if useCfL && lfCorr != 0 && compQRaw[c][0] > 0 {
					dcVal += int32(math.Round(float64(vd.lfQuant[1][bi]) * lfCorr * float64(qRawY[0]) / float64(compQRaw[c][0])))
				}
				if dcVal < -2047 || dcVal > 2047 {
					return nil, formatErr("jbrd", "reconstructed JPEG DC coefficient out of range")
				}
				blks[bi][0] = dcVal
				ac := vd.blockCoeffs[jxlCh][bi]
				var acY []int32
				var scale int64
				if useCfL {
					cIdx := (by/8)*vd.corrW + (bx / 8)
					var cflFactorVal int64
					if jxlCh == 0 {
						cflFactorVal = int64(vd.xFromY[cIdx])
					} else {
						cflFactorVal = int64(vd.bFromY[cIdx])
					}
					if baseCorr == 0 {
						scale = (cflFactorVal << cflFP) / cfDiv
					} else {
						scale = int64(math.Round((baseCorr + float64(cflFactorVal)/float64(cfDiv)) * float64(int64(1)<<cflFP)))
					}
					if scale != 0 {
						acY = vd.blockCoeffs[1][bi]
					}
				}
				if ac != nil || acY != nil {
					for y := range 8 {
						for x := range 8 {
							if x == 0 && y == 0 {
								continue
							}
							tPos := x*8 + y
							var v int64
							if ac != nil {
								v = int64(ac[tPos])
							}
							if acY != nil && acY[tPos] != 0 {
								coeffScale := (scaledQT[tPos]*scale + cflRound) >> cflFP
								v += (int64(acY[tPos])*coeffScale + cflRound) >> cflFP
							}
							if v < -1023 || v > 1023 {
								return nil, formatErr("jbrd", "reconstructed JPEG AC coefficient out of range")
							}
							blks[bi][y*8+x] = int32(v)
						}
					}
				}
			}
		}
		compCoeffs[c] = blks
	}
	var out bytes.Buffer
	out.Write([]byte{0xFF, 0xD8})
	totalICC := 0
	for _, am := range jd.appMarkers {
		if am.typ == 1 {
			totalICC++
		}
	}
	if totalICC > 255 {
		return nil, formatErr("jbrd", "ICC APP2 segment count exceeds 255")
	}
	appIdx, appDataIdx, comIdx, interIdx := 0, 0, 0, 0
	iccIdx, iccOff := 0, 0
	exifIdx, xmlIdx := 0, 0
	qtIdx, huffIdx, scanIdx := 0, 0, 0
	var lastQT [64]int32
	hasLastQT := false
	var dcHuff [4]jpegHuffEncTable
	var acHuff [4]jpegHuffEncTable
	isProgressive := false
	seenDRI := false
	bw := jpegBitWriter{
		out:        &out,
		hasPadding: jd.hasPadding,
		padBits:    jd.paddingBits,
	}
	for _, m := range jd.markers {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		switch {
		case m == 0xC9 || m == 0xCA:
			return nil, unsupportedErr("jbrd", "arithmetic-coded JPEG reconstruction is not supported")
		case m == 0xC0 || m == 0xC1 || m == 0xC2:
			isProgressive = m == 0xC2
			segLen := uint16(8 + 3*numComp)
			out.Write([]byte{0xFF, m, byte(segLen >> 8), byte(segLen), 8})
			out.Write([]byte{byte(hdr.height >> 8), byte(hdr.height), byte(hdr.width >> 8), byte(hdr.width), byte(numComp)})
			for c := range numComp {
				tq := jd.quantTables[jd.compQIdx[c]].index
				out.Write([]byte{jd.compIDs[c], byte((hSamp[c] << 4) | vSamp[c]), tq})
			}
		case m == 0xC4:
			var seg bytes.Buffer
			for {
				if huffIdx >= len(jd.huffCodes) {
					return nil, formatErr("jbrd", "huffman code iterator exhausted")
				}
				hc := jd.huffCodes[huffIdx]
				huffIdx++
				if len(hc.values) == 0 {
					break
				}
				if hc.isAC {
					acHuff[hc.id] = buildJPEGHuffEnc(hc)
				} else {
					dcHuff[hc.id] = buildJPEGHuffEnc(hc)
				}
				tc := byte(0)
				if hc.isAC {
					tc = 1
				}
				seg.WriteByte((tc << 4) | hc.id)
				var counts [17]uint32
				copy(counts[:], hc.counts[:])
				lastNZ := -1
				for i := 1; i <= 16; i++ {
					if counts[i] > 0 {
						lastNZ = i
					}
				}
				if lastNZ > 0 {
					counts[lastNZ]--
				}
				var totalSyms int
				for i := 1; i <= 16; i++ {
					seg.WriteByte(byte(counts[i]))
					totalSyms += int(counts[i])
				}
				for i := range totalSyms {
					seg.WriteByte(byte(hc.values[i]))
				}
				if hc.isLast {
					break
				}
			}
			if seg.Len()+2 > 0xFFFF {
				return nil, formatErr("jbrd", "DHT segment length exceeds 65535")
			}
			segLen := uint16(seg.Len() + 2)
			out.Write([]byte{0xFF, 0xC4, byte(segLen >> 8), byte(segLen)})
			out.Write(seg.Bytes())
		case m == 0xDB:
			var seg bytes.Buffer
			for {
				if qtIdx >= len(jd.quantTables) {
					return nil, formatErr("jbrd", "quant table iterator exhausted")
				}
				curQTIdx := qtIdx
				qt := jd.quantTables[qtIdx]
				qtIdx++
				var qvals [64]int32
				found := false
				for c := range numComp {
					if int(jd.compQIdx[c]) == curQTIdx {
						qvals = compQRaw[c]
						found = true
						break
					}
				}
				if !found {
					for c := range numComp {
						if jd.quantTables[jd.compQIdx[c]].index == qt.index {
							qvals = compQRaw[c]
							found = true
							break
						}
					}
				}
				if !found {
					if !hasLastQT {
						return nil, formatErr("jbrd", "unreferenced first quantization table")
					}
					qvals = lastQT
				} else {
					lastQT = qvals
					hasLastQT = true
				}
				seg.WriteByte((qt.precision << 4) | qt.index)
				for k := range 64 {
					p := jpegZigzag[k]
					y, x := p/8, p%8
					qv := qvals[x*8+y]
					if qt.precision == 0 {
						if qv <= 0 || qv > 255 {
							return nil, formatErr("jbrd", "8-bit quantization value out of range")
						}
						seg.WriteByte(byte(qv))
					} else {
						if qv <= 0 || qv > 65535 {
							return nil, formatErr("jbrd", "16-bit quantization value out of range")
						}
						seg.WriteByte(byte(qv >> 8))
						seg.WriteByte(byte(qv))
					}
				}
				if qt.isLast {
					break
				}
			}
			if seg.Len()+2 > 0xFFFF {
				return nil, formatErr("jbrd", "DHT segment length exceeds 65535")
			}
			segLen := uint16(seg.Len() + 2)
			out.Write([]byte{0xFF, 0xDB, byte(segLen >> 8), byte(segLen)})
			out.Write(seg.Bytes())
		case m == 0xDD:
			seenDRI = true
			out.Write([]byte{0xFF, 0xDD, 0x00, 0x04, byte(jd.restartInterval >> 8), byte(jd.restartInterval)})
		case m >= 0xD0 && m <= 0xD7:
			out.Write([]byte{0xFF, m})
		case m == 0xD9:
			out.Write([]byte{0xFF, 0xD9})
			out.Write(jd.tailData)
		case m >= 0xE0 && m <= 0xEF:
			am := jd.appMarkers[appIdx]
			appIdx++
			out.WriteByte(0xFF)
			switch am.typ {
			case 0:
				out.Write(jd.appData[appDataIdx])
				appDataIdx++
			case 1:
				iccIdx++
				segLen := uint16(am.length - 1)
				out.Write([]byte{0xE2, byte(segLen >> 8), byte(segLen)})
				out.WriteString("ICC_PROFILE\x00")
				out.WriteByte(byte(iccIdx))
				out.WriteByte(byte(totalICC))
				chunkLen := int(am.length) - 17
				if iccOff+chunkLen > len(hdr.iccProfile) {
					return nil, formatErr("jbrd", "ICC profile chunk out of bounds")
				}
				out.Write(hdr.iccProfile[iccOff : iccOff+chunkLen])
				iccOff += chunkLen
			case 2:
				segLen := uint16(am.length - 1)
				out.Write([]byte{0xE1, byte(segLen >> 8), byte(segLen)})
				out.WriteString("Exif\x00\x00")
				if exifIdx >= len(pc.exifs) {
					return nil, formatErr("jbrd", "missing Exif box for APP1")
				}
				exifBytes := pc.exifs[exifIdx]
				var tiffOff uint32
				if exifIdx < len(pc.exifOffsets) {
					tiffOff = pc.exifOffsets[exifIdx]
				}
				if tiffOff > 0 && int(tiffOff) <= len(exifBytes) && int(am.length) == 9+len(exifBytes)-int(tiffOff) {
					out.Write(exifBytes[tiffOff:])
				} else if int(am.length) == 9+len(exifBytes) {
					out.Write(exifBytes)
				} else {
					return nil, formatErr("jbrd", "Exif box length mismatch for APP1")
				}
				exifIdx++
			case 3:
				segLen := uint16(am.length - 1)
				out.Write([]byte{0xE1, byte(segLen >> 8), byte(segLen)})
				out.WriteString("http://ns.adobe.com/xap/1.0/\x00")
				if xmlIdx >= len(pc.xml) {
					return nil, formatErr("jbrd", "missing XML box for APP1")
				}
				if int(am.length) != 32+len(pc.xml[xmlIdx]) {
					return nil, formatErr("jbrd", "XML box length mismatch for APP1")
				}
				out.Write(pc.xml[xmlIdx])
				xmlIdx++
			}
		case m == 0xFE:
			out.WriteByte(0xFF)
			out.Write(jd.comData[comIdx])
			comIdx++
		case m == 0xFF:
			out.Write(jd.intermarkerData[interIdx])
			interIdx++
		case m == 0xDA:
			si := jd.scans[scanIdx]
			sm := jd.scanMore[scanIdx]
			scanIdx++
			segLen := uint16(6 + 2*int(si.numComps))
			out.Write([]byte{0xFF, 0xDA, byte(segLen >> 8), byte(segLen), si.numComps})
			for _, sc := range si.components {
				out.WriteByte(jd.compIDs[sc.compIdx])
				out.WriteByte((sc.dcTblIdx << 4) | sc.acTblIdx)
			}
			out.Write([]byte{si.ss, si.se, (si.ah << 4) | si.al})
			curRI := uint16(0)
			if seenDRI {
				curRI = jd.restartInterval
			}
			if err := encodeJPEGScan(&bw, si, sm, isProgressive, curRI, int(hdr.width), int(hdr.height), mcuCols, mcuRows, maxHS, maxVS, hSamp, vSamp, compBlocksW, compBlocksH, compCoeffs, dcHuff, acHuff); err != nil {
				return nil, err
			}
			needMem, carry := bits.Add64(coeffMem, uint64(out.Len()), 0)
			if carry != 0 {
				needMem = math.MaxUint64
			}
			if err := checkLimitsMemory(opts.Limits, needMem, "reconstructed JPEG buffer"); err != nil {
				return nil, err
			}
		default:
			return nil, formatErrf("jbrd", "unsupported JPEG marker 0x%02x", m)
		}
	}
	if totalICC > 0 && iccOff != len(hdr.iccProfile) {
		return nil, formatErr("jbrd", "ICC profile not fully consumed")
	}
	if appIdx != len(jd.appMarkers) || appDataIdx != len(jd.appData) || comIdx != len(jd.comData) ||
		interIdx != len(jd.intermarkerData) || qtIdx != len(jd.quantTables) || huffIdx != len(jd.huffCodes) || scanIdx != len(jd.scans) {
		return nil, formatErr("jbrd", "unconsumed jbrd metadata entries")
	}
	if bw.hasPadding && bw.padPos != len(bw.padBits) {
		return nil, formatErr("jbrd", "unconsumed JPEG padding bits")
	}
	return out.Bytes(), nil
}

// encodeJPEGScan 按Baseline或Progressive扫描参数将DCT量化系数重新熵编码为JPEG扫描数据
// 入参: bw JPEG位写入器, si 当前扫描头信息, sm 扫描扩展重建信息, isProgressive 是否为渐进式JPEG, restartInterval 重启间隔MCU数, imgW 图像宽度, imgH 图像高度, mcuCols MCU网格列数, mcuRows MCU网格行数, maxHS 最大水平采样因子, maxVS 最大垂直采样因子, hSamp 各分量水平采样因子, vSamp 各分量垂直采样因子, compBlocksW 各分量块网格宽度, compBlocksH 各分量块网格高度, compCoeffs 各分量8x8块量化系数, dcHuff 直流哈夫曼编码表数组, acHuff 交流哈夫曼编码表数组
// 返回: error 哈夫曼符号缺失或位流写出错误
func encodeJPEGScan(
	bw *jpegBitWriter,
	si jbrdScanInfo,
	sm jbrdScanMoreInfo,
	isProgressive bool,
	restartInterval uint16,
	imgW, imgH int,
	mcuCols, mcuRows int,
	maxHS, maxVS int,
	hSamp, vSamp []int,
	compBlocksW, compBlocksH []int,
	compCoeffs [][][64]int32,
	dcHuff [4]jpegHuffEncTable,
	acHuff [4]jpegHuffEncTable,
) error {
	var mcuW, mcuH int
	if si.numComps == 1 {
		c := int(si.components[0].compIdx)
		cw := (imgW*hSamp[c] + maxHS - 1) / maxHS
		ch := (imgH*vSamp[c] + maxVS - 1) / maxVS
		mcuW = (cw + 7) / 8
		mcuH = (ch + 7) / 8
	} else {
		mcuW = mcuCols
		mcuH = mcuRows
	}
	ri := int(restartInterval)
	mcuIdx := 0
	rstCount := 0
	var lastDC [4]int32
	rpIdx := 0
	ezIdx := 0
	nextReset := func() uint32 {
		if rpIdx < len(sm.resetPoints) {
			return sm.resetPoints[rpIdx]
		}
		return ^uint32(0)
	}
	nextEZR := func(blkIdx uint32) int {
		nr := 0
		for ezIdx < len(sm.extraZeroRuns) && sm.extraZeroRuns[ezIdx].blockIdx == blkIdx {
			nr += int(sm.extraZeroRuns[ezIdx].numRuns)
			ezIdx++
		}
		return nr
	}
	writeHuff := func(ht *jpegHuffEncTable, sym uint8) error {
		l := ht.lens[sym]
		if l == 0 {
			return formatErrf("jbrd", "missing huffman symbol 0x%02x", sym)
		}
		bw.writeBits(uint32(ht.codes[sym]), int(l))
		return nil
	}
	if !isProgressive || (si.ss == 0 && si.se == 63 && si.ah == 0 && si.al == 0) {
		blockIdx := uint32(0)
		for my := range mcuH {
			for mx := range mcuW {
				for _, sc := range si.components {
					c := int(sc.compIdx)
					hs, vs := 1, 1
					if si.numComps > 1 {
						hs, vs = hSamp[c], vSamp[c]
					}
					dHt := &dcHuff[sc.dcTblIdx]
					aHt := &acHuff[sc.acTblIdx]
					cbw := compBlocksW[c]
					cbh := compBlocksH[c]
					for dy := range vs {
						by := min(my*vs+dy, cbh-1)
						for dx := range hs {
							bx := min(mx*hs+dx, cbw-1)
							blk := &compCoeffs[c][by*cbw+bx]
							diff := blk[0] - lastDC[c]
							if diff < -2047 || diff > 2047 {
								return formatErr("jbrd", "reconstructed JPEG DC diff out of range")
							}
							lastDC[c] = blk[0]
							cat := jpegCategory(diff)
							if err := writeHuff(dHt, uint8(cat)); err != nil {
								return err
							}
							if cat > 0 {
								bw.writeBits(jpegEncodeAmp(diff, cat), cat)
							}
							r := 0
							for k := 1; k < 64; k++ {
								v := blk[jpegZigzag[k]]
								if v == 0 {
									r++
									continue
								}
								for r >= 16 {
									if err := writeHuff(aHt, 0xF0); err != nil {
										return err
									}
									r -= 16
								}
								s := jpegCategory(v)
								if err := writeHuff(aHt, uint8((r<<4)|s)); err != nil {
									return err
								}
								bw.writeBits(jpegEncodeAmp(v, s), s)
								r = 0
							}
							extraRuns := nextEZR(blockIdx)
							if extraRuns*16 > r {
								return formatErr("jbrd", "extra zero runs exceed remaining zeros")
							}
							for range extraRuns {
								if err := writeHuff(aHt, 0xF0); err != nil {
									return err
								}
								r -= 16
							}
							if r > 0 {
								if err := writeHuff(aHt, 0x00); err != nil {
									return err
								}
							}
							blockIdx++
						}
					}
				}
				mcuIdx++
				if ri > 0 && mcuIdx%ri == 0 && mcuIdx < mcuW*mcuH {
					if err := bw.flushByte(); err != nil {
						return err
					}
					bw.out.Write([]byte{0xFF, byte(0xD0 + (rstCount & 7))})
					rstCount++
					lastDC = [4]int32{}
				}
			}
		}
		if rpIdx != len(sm.resetPoints) || ezIdx != len(sm.extraZeroRuns) {
			return formatErr("jbrd", "unconsumed scan metadata")
		}
		return bw.flushByte()
	}
	if si.ss == 0 {
		for my := range mcuH {
			for mx := range mcuW {
				for _, sc := range si.components {
					c := int(sc.compIdx)
					hs, vs := 1, 1
					if si.numComps > 1 {
						hs, vs = hSamp[c], vSamp[c]
					}
					dHt := &dcHuff[sc.dcTblIdx]
					cbw := compBlocksW[c]
					cbh := compBlocksH[c]
					for dy := range vs {
						by := min(my*vs+dy, cbh-1)
						for dx := range hs {
							bx := min(mx*hs+dx, cbw-1)
							v := compCoeffs[c][by*cbw+bx][0]
							if si.ah == 0 {
								sv := v >> si.al
								diff := sv - lastDC[c]
								if diff < -2047 || diff > 2047 {
									return formatErr("jbrd", "reconstructed JPEG DC diff out of range")
								}
								lastDC[c] = sv
								cat := jpegCategory(diff)
								if err := writeHuff(dHt, uint8(cat)); err != nil {
									return err
								}
								if cat > 0 {
									bw.writeBits(jpegEncodeAmp(diff, cat), cat)
								}
							} else {
								bw.writeBits(uint32((v>>si.al)&1), 1)
							}
						}
					}
				}
				mcuIdx++
				if ri > 0 && mcuIdx%ri == 0 && mcuIdx < mcuW*mcuH {
					if err := bw.flushByte(); err != nil {
						return err
					}
					bw.out.Write([]byte{0xFF, byte(0xD0 + (rstCount & 7))})
					rstCount++
					lastDC = [4]int32{}
				}
			}
		}
		if rpIdx != len(sm.resetPoints) || ezIdx != len(sm.extraZeroRuns) {
			return formatErr("jbrd", "unconsumed scan metadata")
		}
		return bw.flushByte()
	}
	sc := si.components[0]
	c := int(sc.compIdx)
	aHt := &acHuff[sc.acTblIdx]
	cbw := compBlocksW[c]
	cbh := compBlocksH[c]
	eobRun := 0
	var refBuf []uint8
	flushEOB := func() error {
		if eobRun == 0 {
			return nil
		}
		s := bits.Len32(uint32(eobRun)) - 1
		if err := writeHuff(aHt, uint8(s<<4)); err != nil {
			return err
		}
		if s > 0 {
			bw.writeBits(uint32(eobRun&((1<<s)-1)), s)
		}
		for _, b := range refBuf {
			bw.writeBits(uint32(b), 1)
		}
		eobRun = 0
		refBuf = refBuf[:0]
		return nil
	}
	blockIdx := uint32(0)
	if si.ah == 0 {
		for my := range mcuH {
			for mx := range mcuW {
				if blockIdx == nextReset() {
					if err := flushEOB(); err != nil {
						return err
					}
					for rpIdx < len(sm.resetPoints) && sm.resetPoints[rpIdx] == blockIdx {
						rpIdx++
					}
				}
				by := min(my, cbh-1)
				bx := min(mx, cbw-1)
				blk := &compCoeffs[c][by*cbw+bx]
				extraRuns := nextEZR(blockIdx)
				r := 0
				hasAny := false
				for k := int(si.ss); k <= int(si.se); k++ {
					rawV := blk[jpegZigzag[k]]
					var v int32
					if rawV < 0 {
						v = -((-rawV) >> si.al)
					} else {
						v = rawV >> si.al
					}
					if v == 0 {
						r++
						continue
					}
					if !hasAny {
						if err := flushEOB(); err != nil {
							return err
						}
						hasAny = true
					}
					for r >= 16 {
						if err := writeHuff(aHt, 0xF0); err != nil {
							return err
						}
						r -= 16
					}
					s := jpegCategory(v)
					if err := writeHuff(aHt, uint8((r<<4)|s)); err != nil {
						return err
					}
					bw.writeBits(jpegEncodeAmp(v, s), s)
					r = 0
				}
				if extraRuns > 0 {
					if extraRuns*16 > r {
						return formatErr("jbrd", "extra zero runs exceed remaining zeros")
					}
					if !hasAny {
						if err := flushEOB(); err != nil {
							return err
						}
					}
					for range extraRuns {
						if err := writeHuff(aHt, 0xF0); err != nil {
							return err
						}
						r -= 16
					}
				}
				if r > 0 {
					eobRun++
					if eobRun == 0x7FFF {
						if err := flushEOB(); err != nil {
							return err
						}
					}
				}
				blockIdx++
				mcuIdx++
				if ri > 0 && mcuIdx%ri == 0 && mcuIdx < mcuW*mcuH {
					if err := flushEOB(); err != nil {
						return err
					}
					if err := bw.flushByte(); err != nil {
						return err
					}
					bw.out.Write([]byte{0xFF, byte(0xD0 + (rstCount & 7))})
					rstCount++
				}
			}
		}
		if err := flushEOB(); err != nil {
			return err
		}
		if rpIdx != len(sm.resetPoints) || ezIdx != len(sm.extraZeroRuns) {
			return formatErr("jbrd", "unconsumed scan metadata")
		}
		return bw.flushByte()
	}
	var absVals [64]int32
	var pendingRef [64]uint8
	for my := range mcuH {
		for mx := range mcuW {
			if blockIdx == nextReset() {
				if err := flushEOB(); err != nil {
					return err
				}
				for rpIdx < len(sm.resetPoints) && sm.resetPoints[rpIdx] == blockIdx {
					rpIdx++
				}
			}
			by := min(my, cbh-1)
			bx := min(mx, cbw-1)
			blk := &compCoeffs[c][by*cbw+bx]
			extraZRL := nextEZR(blockIdx)
			eob := int(si.ss) - 1
			for k := int(si.ss); k <= int(si.se); k++ {
				v := blk[jpegZigzag[k]]
				if v < 0 {
					v = -v
				}
				av := v >> si.al
				absVals[k] = av
				if av == 1 {
					eob = k
				}
			}
			r := 0
			pLen := 0
			for k := int(si.ss); k <= eob; k++ {
				av := absVals[k]
				if av == 0 {
					r++
					if r == 16 {
						if err := flushEOB(); err != nil {
							return err
						}
						if err := writeHuff(aHt, 0xF0); err != nil {
							return err
						}
						for i := range pLen {
							bw.writeBits(uint32(pendingRef[i]), 1)
						}
						pLen = 0
						r = 0
					}
					continue
				}
				if av > 1 {
					pendingRef[pLen] = uint8(av & 1)
					pLen++
					continue
				}
				if err := flushEOB(); err != nil {
					return err
				}
				signBit := uint32(1)
				if blk[jpegZigzag[k]] < 0 {
					signBit = 0
				}
				if err := writeHuff(aHt, uint8((r<<4)|1)); err != nil {
					return err
				}
				bw.writeBits(signBit, 1)
				for i := range pLen {
					bw.writeBits(uint32(pendingRef[i]), 1)
				}
				pLen = 0
				r = 0
			}
			for k := eob + 1; k <= int(si.se); k++ {
				av := absVals[k]
				if av > 1 {
					pendingRef[pLen] = uint8(av & 1)
					pLen++
					continue
				}
				r++
				if r == 16 && extraZRL > 0 {
					if err := flushEOB(); err != nil {
						return err
					}
					if err := writeHuff(aHt, 0xF0); err != nil {
						return err
					}
					for i := range pLen {
						bw.writeBits(uint32(pendingRef[i]), 1)
					}
					pLen = 0
					r = 0
					extraZRL--
				}
			}
			if extraZRL > 0 {
				return formatErr("jbrd", "extra zero runs exceed trailing zeros in progressive AC refinement scan")
			}
			if r > 0 || pLen > 0 {
				eobRun++
				refBuf = append(refBuf, pendingRef[:pLen]...)
				if eobRun == 0x7FFF {
					if err := flushEOB(); err != nil {
						return err
					}
				}
			}
			blockIdx++
			mcuIdx++
			if ri > 0 && mcuIdx%ri == 0 && mcuIdx < mcuW*mcuH {
				if err := flushEOB(); err != nil {
					return err
				}
				if err := bw.flushByte(); err != nil {
					return err
				}
				bw.out.Write([]byte{0xFF, byte(0xD0 + (rstCount & 7))})
				rstCount++
			}
		}
	}
	if err := flushEOB(); err != nil {
		return err
	}
	if rpIdx != len(sm.resetPoints) || ezIdx != len(sm.extraZeroRuns) {
		return formatErr("jbrd", "unconsumed scan metadata")
	}
	return bw.flushByte()
}

// buildJPEGHuffDec 根据JPEG标准DHT段的码长计数与符号列表构建规范哈夫曼解码表
// 入参: counts 1至16位各码长的符号数量, values 按码长顺序排列的符号值切片
// 返回: jpegHuffDecTable 构建完成的哈夫曼解码表
func buildJPEGHuffDec(counts [16]uint8, values []uint8) jpegHuffDecTable {
	var t jpegHuffDecTable
	t.valid = true
	t.values = values
	code := int32(0)
	vIdx := int32(0)
	for l := 1; l <= 16; l++ {
		cnt := int32(counts[l-1])
		if cnt == 0 {
			t.maxCode[l] = -1
		} else {
			t.valPtr[l] = vIdx
			t.minCode[l] = code
			vIdx += cnt
			code += cnt
			t.maxCode[l] = code - 1
		}
		code <<= 1
	}
	return t
}

// jpegExtend 按JPEG标准幅值扩展规则将无符号附加比特还原为有符号系数值
// 入参: v 读取的无符号附加比特值, cat 幅值类别位宽
// 返回: int32 还原后的有符号系数值
func jpegExtend(v uint32, cat int) int32 {
	if cat == 0 {
		return 0
	}
	half := uint32(1) << (cat - 1)
	if v < half {
		return int32(v) - int32((1<<cat)-1)
	}
	return int32(v)
}

// parseJPEGForTranscode 解析Baseline或Progressive JPEG字节流并提取重建元数据与全部DCT量化系数
// 入参: raw 原始JPEG文件字节切片, limits 像素与内存资源上限配置, allowArbitrarySampling 是否允许非1/2采样因子用于跳过重建转码
// 返回: *parsedJPEG 解析结果及jbrd重建数据, error 格式、能力或限额错误
func parseJPEGForTranscode(raw []byte, limits Limits, allowArbitrarySampling bool) (*parsedJPEG, error) {
	if len(raw) < 4 || raw[0] != 0xFF || raw[1] != 0xD8 {
		return nil, formatErr("jpeg", "missing SOI marker")
	}
	jd := &jbrdData{}
	pj := &parsedJPEG{jd: jd, iccChunks: make(map[int][]byte)}
	type app11Group struct {
		en    uint16
		parts map[uint32][]byte
	}
	var app11Groups []*app11Group
	var dcDec [4]jpegHuffDecTable
	var acDec [4]jpegHuffDecTable
	var definedQT [4]bool
	var scanProg [4][64]uint16
	var allPadBits []bool
	anyZeroPad := false
	pos := 2
	sofSeen := false
	mcuCols, mcuRows := 0, 0
	maxHS, maxVS := 1, 1
	var usedMem uint64
	addMem := func(n uint64, detail string) error {
		nextMem, carry := bits.Add64(usedMem, n, 0)
		if carry != 0 {
			nextMem = math.MaxUint64
		}
		usedMem = nextMem
		return checkLimitsMemory(limits, usedMem, detail)
	}
	appendIntermarker := func(chunk []byte) error {
		if err := addMem(uint64(len(chunk)), "JPEG intermarker metadata"); err != nil {
			return err
		}
		for len(chunk) > 0 {
			n := min(len(chunk), 65535)
			jd.markers = append(jd.markers, 0xFF)
			jd.intermarkerLens = append(jd.intermarkerLens, uint32(n))
			jd.intermarkerData = append(jd.intermarkerData, chunk[:n])
			chunk = chunk[n:]
		}
		return nil
	}
	for pos < len(raw) {
		if raw[pos] != 0xFF {
			start := pos
			for pos < len(raw) && raw[pos] != 0xFF {
				pos++
			}
			if err := appendIntermarker(raw[start:pos]); err != nil {
				return nil, err
			}
			continue
		}
		ffStart := pos
		for pos < len(raw) && raw[pos] == 0xFF {
			pos++
		}
		if pos >= len(raw) {
			break
		}
		if pos-ffStart > 1 {
			if err := appendIntermarker(raw[ffStart : pos-1]); err != nil {
				return nil, err
			}
		}
		m := raw[pos]
		pos++
		if m == 0xD9 {
			jd.markers = append(jd.markers, 0xD9)
			if pos < len(raw) {
				if len(raw)-pos > 65793+(1<<22)-1 {
					return nil, unsupportedErr("jpeg", "JPEG tail data exceeds jbrd limit")
				}
				jd.tailData = raw[pos:]
				jd.tailDataLen = uint32(len(jd.tailData))
			}
			break
		}
		if m == 0x01 {
			if err := appendIntermarker([]byte{0xFF, 0x01}); err != nil {
				return nil, err
			}
			continue
		}
		if m == 0xD8 {
			return nil, formatErr("jpeg", "unexpected duplicate SOI marker")
		}
		if m == 0x00 || m < 0xC0 {
			return nil, formatErrf("jpeg", "unexpected marker 0x%02x", m)
		}
		if m >= 0xD0 && m <= 0xD7 {
			jd.markers = append(jd.markers, m)
			continue
		}
		if pos+2 > len(raw) {
			return nil, formatErr("jpeg", "truncated segment length")
		}
		segLen := int(binary.BigEndian.Uint16(raw[pos : pos+2]))
		if segLen < 2 || pos+segLen > len(raw) {
			return nil, formatErr("jpeg", "invalid segment length")
		}
		segBody := raw[pos+2 : pos+segLen]
		switch {
		case m == 0xC3 || (m >= 0xC5 && m <= 0xC7) || (m >= 0xC9 && m <= 0xCB) || (m >= 0xCD && m <= 0xCF):
			return nil, unsupportedErr("jpeg", "unsupported JPEG SOF coding process")
		case m == 0xC0 || m == 0xC1 || m == 0xC2:
			if sofSeen {
				return nil, formatErr("jpeg", "multiple SOF markers")
			}
			if len(segBody) < 6 {
				return nil, formatErr("jpeg", "truncated SOF")
			}
			prec := segBody[0]
			if prec != 8 && !(allowArbitrarySampling && prec == 12 && (m == 0xC1 || m == 0xC2)) {
				return nil, unsupportedErr("jpeg", "only 8-bit sample precision is supported (12-bit extended/progressive requires SkipReconstruction)")
			}
			pj.precision = prec
			pj.height = int(binary.BigEndian.Uint16(segBody[1:3]))
			pj.width = int(binary.BigEndian.Uint16(segBody[3:5]))
			if pj.width <= 0 || (pj.height <= 0 && !allowArbitrarySampling) {
				return nil, formatErr("jpeg", "zero SOF dimensions")
			}
			if pj.height <= 0 && m == 0xC2 {
				return nil, unsupportedErr("jpeg", "progressive JPEG with DNL is not supported")
			}
			if pj.height > 0 {
				if err := checkLimitsPixels(limits, uint64(pj.width), uint64(pj.height)); err != nil {
					return nil, err
				}
			}
			nc := int(segBody[5])
			if nc != 1 && nc != 3 && nc != 4 {
				return nil, unsupportedErr("jpeg", "only 1, 3 or 4 component JPEG is supported")
			}
			if len(segBody) != 6+3*nc {
				return nil, formatErr("jpeg", "invalid SOF length")
			}
			pj.isProgressive = m == 0xC2
			jd.markers = append(jd.markers, m)
			jd.numComp = nc
			jd.isGrey = nc == 1
			jd.compIDs = make([]uint8, nc)
			jd.compQIdx = make([]uint8, nc)
			pj.hSamp = make([]int, nc)
			pj.vSamp = make([]int, nc)
			var seenCID [256]bool
			for i := range nc {
				cid := segBody[6+i*3]
				hv := segBody[6+i*3+1]
				qi := segBody[6+i*3+2]
				hs := int(hv >> 4)
				vs := int(hv & 0x0F)
				if seenCID[cid] {
					return nil, formatErr("jpeg", "duplicate SOF component id")
				}
				seenCID[cid] = true
				if hs < 1 || hs > 4 || vs < 1 || vs > 4 || qi > 3 {
					return nil, formatErr("jpeg", "invalid sampling factor or quant table index")
				}
				if !allowArbitrarySampling && ((hs != 1 && hs != 2) || (vs != 1 && vs != 2)) {
					return nil, unsupportedErr("jpeg", "unsupported sampling factor or quant table index")
				}
				jd.compIDs[i] = cid
				jd.compQIdx[i] = qi
				pj.hSamp[i] = hs
				pj.vSamp[i] = vs
				if hs > maxHS {
					maxHS = hs
				}
				if vs > maxVS {
					maxVS = vs
				}
			}
			switch {
			case nc == 1 && jd.compIDs[0] == 1:
				jd.compType = 0
			case nc == 3 && jd.compIDs[0] == 1 && jd.compIDs[1] == 2 && jd.compIDs[2] == 3:
				jd.compType = 1
			case nc == 3 && jd.compIDs[0] == 'R' && jd.compIDs[1] == 'G' && jd.compIDs[2] == 'B':
				jd.compType = 2
			default:
				jd.compType = 3
			}
			mcuCols = (pj.width + 8*maxHS - 1) / (8 * maxHS)
			mcuRows = (pj.height + 8*maxVS - 1) / (8 * maxVS)
			pj.compBlocksW = make([]int, nc)
			pj.compBlocksH = make([]int, nc)
			var totalBlocks uint64
			for i := range nc {
				bw := mcuCols * pj.hSamp[i]
				bh := mcuRows * pj.vSamp[i]
				if nc == 1 {
					bw = (pj.width + 7) / 8
					bh = (pj.height + 7) / 8
				}
				pj.compBlocksW[i] = bw
				pj.compBlocksH[i] = bh
				totalBlocks += uint64(bw) * uint64(bh)
			}
			if err := addMem(totalBlocks*256, "JPEG DCT coefficients"); err != nil {
				return nil, err
			}
			pj.compCoeffs = make([][][64]int32, nc)
			for i := range nc {
				pj.compCoeffs[i] = make([][64]int32, pj.compBlocksW[i]*pj.compBlocksH[i])
			}
			sofSeen = true
			pos += segLen
		case m == 0xDB:
			if len(segBody) == 0 {
				return nil, formatErr("jpeg", "empty DQT segment")
			}
			jd.markers = append(jd.markers, 0xDB)
			off := 0
			for off < len(segBody) {
				pq := segBody[off] >> 4
				tq := segBody[off] & 0x0F
				off++
				if pq > 1 || tq > 3 {
					return nil, formatErr("jpeg", "invalid DQT header")
				}
				step := 1
				if pq == 1 {
					step = 2
				}
				if off+64*step > len(segBody) {
					return nil, formatErr("jpeg", "truncated DQT table")
				}
				var qTbl [64]int32
				for k := range 64 {
					var v int32
					if pq == 0 {
						v = int32(segBody[off+k])
					} else {
						v = int32(binary.BigEndian.Uint16(segBody[off+k*2 : off+k*2+2]))
					}
					if v == 0 {
						return nil, formatErr("jpeg", "zero quantization table entry")
					}
					p := jpegZigzag[k]
					y, x := p/8, p%8
					qTbl[x*8+y] = v
				}
				if definedQT[tq] && pj.quantVals[tq] != qTbl && !allowArbitrarySampling {
					return nil, unsupportedErr("jpeg", "redefined quantization table with different values")
				}
				pj.quantVals[tq] = qTbl
				definedQT[tq] = true
				off += 64 * step
				jd.quantTables = append(jd.quantTables, jbrdQuantTable{
					precision: pq,
					index:     tq,
					isLast:    off == len(segBody),
				})
			}
			pos += segLen
		case m == 0xC4:
			jd.markers = append(jd.markers, 0xC4)
			if len(segBody) == 0 {
				jd.huffCodes = append(jd.huffCodes, jbrdHuffmanCode{isLast: true})
				pos += segLen
				continue
			}
			off := 0
			for off < len(segBody) {
				if off+17 > len(segBody) {
					return nil, formatErr("jpeg", "truncated DHT table")
				}
				tc := segBody[off] >> 4
				th := segBody[off] & 0x0F
				off++
				if tc > 1 || th > 3 {
					return nil, formatErr("jpeg", "invalid DHT header")
				}
				var rawCounts [16]uint8
				var hc jbrdHuffmanCode
				hc.isAC = tc == 1
				hc.id = th
				sum := 0
				lastNZ := 1
				space := 1
				for i := range 16 {
					c := segBody[off+i]
					rawCounts[i] = c
					hc.counts[i+1] = uint32(c)
					sum += int(c)
					space = (space << 1) - int(c)
					if space < 0 {
						return nil, formatErr("jpeg", "oversubscribed DHT huffman table")
					}
					if c > 0 {
						lastNZ = i + 1
					}
				}
				space -= 1 << (16 - lastNZ)
				if space < 0 {
					return nil, formatErr("jpeg", "oversubscribed DHT huffman table")
				}
				off += 16
				if sum > 256 || off+sum > len(segBody) {
					return nil, formatErr("jpeg", "invalid or truncated DHT symbols")
				}
				if hc.counts[lastNZ] >= 255 && lastNZ == 16 {
					return nil, unsupportedErr("jpeg", "DHT symbol count exceeds jbrd limit")
				}
				vals := append([]uint8(nil), segBody[off:off+sum]...)
				off += sum
				var seenSym [256]bool
				for _, v := range vals {
					if seenSym[v] {
						return nil, formatErr("jpeg", "duplicate DHT huffman symbol")
					}
					seenSym[v] = true
				}
				if hc.counts[lastNZ] >= 255 {
					hc.counts[lastNZ+1]++
				} else {
					hc.counts[lastNZ]++
				}
				hc.values = make([]uint32, sum+1)
				for i, v := range vals {
					hc.values[i] = uint32(v)
				}
				hc.values[sum] = 256
				hc.isLast = off == len(segBody)
				jd.huffCodes = append(jd.huffCodes, hc)
				if tc == 0 {
					dcDec[th] = buildJPEGHuffDec(rawCounts, vals)
				} else {
					acDec[th] = buildJPEGHuffDec(rawCounts, vals)
				}
			}
			pos += segLen
		case m == 0xDC:
			if !sofSeen || len(segBody) != 2 {
				return nil, formatErr("jpeg", "invalid DNL segment")
			}
			dnlH := int(binary.BigEndian.Uint16(segBody))
			if dnlH <= 0 {
				return nil, formatErr("jpeg", "zero DNL height")
			}
			if !allowArbitrarySampling {
				return nil, unsupportedErr("jpeg", "DNL marker requires SkipReconstruction")
			}
			if pj.height == 0 {
				if err := checkLimitsPixels(limits, uint64(pj.width), uint64(dnlH)); err != nil {
					return nil, err
				}
				pj.height = dnlH
				mcuRows = (pj.height + 8*maxVS - 1) / (8 * maxVS)
				for i := range jd.numComp {
					bh := mcuRows * pj.vSamp[i]
					if jd.numComp == 1 {
						bh = (pj.height + 7) / 8
					}
					need := pj.compBlocksW[i] * bh
					if len(pj.compCoeffs[i]) < need {
						if err := addMem(uint64(need-len(pj.compCoeffs[i]))*256, "JPEG DNL DCT coefficients"); err != nil {
							return nil, err
						}
						grown := make([][64]int32, need)
						copy(grown, pj.compCoeffs[i])
						pj.compCoeffs[i] = grown
					} else if len(pj.compCoeffs[i]) > need {
						pj.compCoeffs[i] = pj.compCoeffs[i][:need]
					}
					pj.compBlocksH[i] = bh
				}
			}
			pos += segLen
		case m == 0xDD:
			if len(segBody) != 2 {
				return nil, formatErr("jpeg", "invalid DRI length")
			}
			riVal := binary.BigEndian.Uint16(segBody)
			if jd.hasDRI && jd.restartInterval != riVal && !allowArbitrarySampling {
				return nil, unsupportedErr("jpeg", "JPEG changes restart interval across scans")
			}
			jd.markers = append(jd.markers, 0xDD)
			jd.hasDRI = true
			jd.restartInterval = riVal
			pos += segLen
		case m >= 0xE0 && m <= 0xEF:
			if err := addMem(uint64(1+segLen), "JPEG APP metadata"); err != nil {
				return nil, err
			}
			jd.markers = append(jd.markers, m)
			fullApp := make([]byte, 1+segLen)
			fullApp[0] = m
			copy(fullApp[1:], raw[pos:pos+segLen])
			appIdx := len(jd.appMarkers)
			jd.appMarkers = append(jd.appMarkers, jbrdAppMarker{typ: 0, length: uint32(len(fullApp))})
			jd.appData = append(jd.appData, fullApp)
			if m == 0xE0 && len(segBody) >= 5 && string(segBody[:5]) == "JFIF\x00" {
				pj.hasAPP0 = true
			} else if m == 0xEE && len(segBody) >= 12 && string(segBody[:5]) == "Adobe" {
				pj.hasAdobeAPP14 = true
				pj.adobeTransform = segBody[11]
			} else if m == 0xE2 && len(segBody) >= 14 && string(segBody[:12]) == "ICC_PROFILE\x00" {
				seq := int(segBody[12])
				tot := int(segBody[13])
				pj.iccSeqOrder = append(pj.iccSeqOrder, seq)
				pj.iccAppIdxs = append(pj.iccAppIdxs, appIdx)
				if seq < 1 || tot < 1 || seq > tot {
					pj.iccInvalid = true
				} else if pj.iccTotal > 0 && pj.iccTotal != tot {
					pj.iccInvalid = true
				} else if _, dup := pj.iccChunks[seq]; dup {
					pj.iccInvalid = true
				} else {
					pj.iccChunks[seq] = append([]byte(nil), segBody[14:]...)
					pj.iccTotal = tot
				}
			} else if m == 0xE1 && len(segBody) > 6 && string(segBody[:6]) == "Exif\x00\x00" {
				pj.exifAppIdxs = append(pj.exifAppIdxs, appIdx)
				pj.exifs = append(pj.exifs, append([]byte(nil), segBody[6:]...))
			} else if m == 0xE1 && len(segBody) >= 29 && string(segBody[:29]) == "http://ns.adobe.com/xap/1.0/\x00" {
				pj.xmpAppIdxs = append(pj.xmpAppIdxs, appIdx)
				xmpBody := make([]byte, len(segBody)-29)
				copy(xmpBody, segBody[29:])
				pj.xmls = append(pj.xmls, xmpBody)
			} else if m == 0xEB && len(segBody) > 8 && segBody[0] == 'J' && segBody[1] == 'P' {
				en := binary.BigEndian.Uint16(segBody[2:4])
				seq := binary.BigEndian.Uint32(segBody[4:8])
				if seq >= 1 {
					var grp *app11Group
					for i := len(app11Groups) - 1; i >= 0; i-- {
						if app11Groups[i].en == en {
							if _, exists := app11Groups[i].parts[seq]; !exists {
								grp = app11Groups[i]
							}
							break
						}
					}
					if grp == nil {
						grp = &app11Group{en: en, parts: make(map[uint32][]byte)}
						app11Groups = append(app11Groups, grp)
					}
					grp.parts[seq] = append([]byte(nil), segBody[8:]...)
				}
			}
			pos += segLen
		case m == 0xFE:
			if err := addMem(uint64(1+segLen), "JPEG COM metadata"); err != nil {
				return nil, err
			}
			jd.markers = append(jd.markers, 0xFE)
			comBytes := make([]byte, 1+segLen)
			comBytes[0] = 0xFE
			copy(comBytes[1:], raw[pos:pos+segLen])
			jd.comLengths = append(jd.comLengths, uint32(len(comBytes)))
			jd.comData = append(jd.comData, comBytes)
			pos += segLen
		case m == 0xDA:
			if !sofSeen {
				return nil, formatErr("jpeg", "SOS before SOF")
			}
			if len(segBody) < 4 {
				return nil, formatErr("jpeg", "truncated SOS")
			}
			ns := int(segBody[0])
			if ns < 1 || ns > jd.numComp || len(segBody) != 1+2*ns+3 {
				return nil, formatErr("jpeg", "invalid SOS length or component count")
			}
			si := jbrdScanInfo{
				numComps:   uint8(ns),
				components: make([]jbrdScanComp, ns),
			}
			var seenScanComp [4]bool
			for i := range ns {
				cid := segBody[1+2*i]
				tdta := segBody[1+2*i+1]
				td := tdta >> 4
				ta := tdta & 0x0F
				if td > 3 || ta > 3 {
					return nil, formatErr("jpeg", "invalid SOS huffman table index")
				}
				cIdx := -1
				for j, id := range jd.compIDs {
					if id == cid {
						cIdx = j
						break
					}
				}
				if cIdx < 0 {
					return nil, formatErrf("jpeg", "unknown scan component id %d", cid)
				}
				if seenScanComp[cIdx] {
					return nil, formatErr("jpeg", "duplicate component in SOS")
				}
				seenScanComp[cIdx] = true
				si.components[i] = jbrdScanComp{
					compIdx:  uint8(cIdx),
					dcTblIdx: td,
					acTblIdx: ta,
				}
			}
			si.ss = segBody[1+2*ns]
			si.se = segBody[1+2*ns+1]
			ahal := segBody[1+2*ns+2]
			si.ah = ahal >> 4
			si.al = ahal & 0x0F
			if si.ss > si.se || si.se >= 64 || si.al > 13 || si.ah > 13 {
				return nil, formatErr("jpeg", "invalid SOS spectral or approximation parameters")
			}
			if pj.isProgressive {
				if si.ah > 0 && si.ah != si.al+1 {
					return nil, formatErr("jpeg", "invalid progressive successive approximation Ah/Al")
				}
				if si.ss == 0 && si.se != 0 && !(si.se == 63 && si.ah == 0 && si.al == 0) {
					return nil, formatErr("jpeg", "invalid progressive DC scan Se")
				}
				if si.ss > 0 && si.numComps != 1 {
					return nil, formatErr("jpeg", "progressive AC scan must have 1 component")
				}
				for _, sc := range si.components {
					c := int(sc.compIdx)
					for k := int(si.ss); k <= int(si.se); k++ {
						if si.ah == 0 {
							if scanProg[c][k] != 0 {
								return nil, formatErr("jpeg", "overlapping progressive scan progression")
							}
							scanProg[c][k] = uint16((1<<14)-1) &^ ((uint16(1) << si.al) - 1)
						} else {
							if scanProg[c][k]&(uint16(1)<<si.ah) == 0 || scanProg[c][k]&(uint16(1)<<si.al) != 0 {
								return nil, formatErr("jpeg", "out-of-order progressive refinement scan")
							}
							scanProg[c][k] |= uint16(1) << si.al
						}
					}
				}
			} else if si.ss != 0 || si.se != 63 || si.ah != 0 || si.al != 0 {
				return nil, formatErr("jpeg", "invalid baseline SOS spectral parameters")
			}
			jd.markers = append(jd.markers, 0xDA)
			jd.scans = append(jd.scans, si)
			pos += segLen
			sm, pads, nextPos, err := decodeJPEGScan(raw, pos, si, pj, jd.restartInterval, mcuCols, mcuRows, maxHS, maxVS, dcDec, acDec, allowArbitrarySampling, limits)
			if err != nil {
				return nil, err
			}
			jd.scanMore = append(jd.scanMore, sm)
			for _, b := range pads {
				if !b {
					anyZeroPad = true
				}
			}
			allPadBits = append(allPadBits, pads...)
			pos = nextPos
		default:
			rawSeg := make([]byte, 2+segLen)
			rawSeg[0] = 0xFF
			rawSeg[1] = m
			copy(rawSeg[2:], raw[pos:pos+segLen])
			if err := appendIntermarker(rawSeg); err != nil {
				return nil, err
			}
			pos += segLen
		}
	}
	if !sofSeen || pj.height <= 0 || len(jd.markers) == 0 || jd.markers[len(jd.markers)-1] != 0xD9 || len(jd.scans) == 0 || len(jd.quantTables) == 0 || (!allowArbitrarySampling && len(jd.quantTables) > 4) {
		return nil, formatErr("jpeg", "incomplete or unsupported JPEG stream")
	}
	if anyZeroPad {
		jd.hasPadding = true
		jd.paddingBits = allPadBits
	}
	for _, grp := range app11Groups {
		p1, ok := grp.parts[1]
		if !ok || len(p1) < 8 || string(p1[4:8]) != "jumb" {
			continue
		}
		rawSz := binary.BigEndian.Uint32(p1[:4])
		hdrLen := 8
		var expectLen uint64
		hasExpect := false
		if rawSz == 1 {
			if len(p1) < 16 {
				continue
			}
			hdrLen = 16
			xl := binary.BigEndian.Uint64(p1[8:16])
			if xl >= 16 {
				expectLen = xl - 16
				hasExpect = true
			}
		} else if rawSz >= 8 {
			expectLen = uint64(rawSz - 8)
			hasExpect = true
		}
		firstHdr := p1[:hdrLen]
		var buf bytes.Buffer
		if len(p1) > hdrLen {
			buf.Write(p1[hdrLen:])
		}
		for seq := uint32(2); ; seq++ {
			seg, ok := grp.parts[seq]
			if !ok {
				break
			}
			if len(seg) >= hdrLen && bytes.Equal(seg[:hdrLen], firstHdr) {
				if len(seg) > hdrLen {
					buf.Write(seg[hdrLen:])
				}
			} else {
				buf.Write(seg)
			}
			if hasExpect && uint64(buf.Len()) >= expectLen {
				break
			}
		}
		if buf.Len() > 0 {
			payload := buf.Bytes()
			if hasExpect && uint64(len(payload)) > expectLen {
				payload = payload[:expectLen]
			}
			pj.jumbfs = append(pj.jumbfs, append([]byte(nil), payload...))
		}
	}
	return pj, nil
}

// decodeJPEGScan 解码单次JPEG扫描段的熵编码数据并记录重建所需的重置点、额外零游程与填充比特
// 入参: raw 原始JPEG字节切片, startPos 扫描熵编码数据起始字节偏移, si 当前扫描头信息, pj 目标JPEG解析结果, restartInterval 重启间隔MCU数, mcuCols MCU网格列数, mcuRows MCU网格行数（DNL模式下为0）, maxHS 最大水平采样因子, maxVS 最大垂直采样因子, dcDec 直流哈夫曼解码表数组, acDec 交流哈夫曼解码表数组, allowNonReconstruct 是否允许非重建兼容语法（12位、DNL、多0xFF填充RST）, limits 像素与内存资源上限
// 返回: jbrdScanMoreInfo 当前扫描的扩展重建信息, []bool 扫描内收集的填充比特切片, int 扫描结束后的下一个标记字节偏移, error 解码错误
func decodeJPEGScan(
	raw []byte,
	startPos int,
	si jbrdScanInfo,
	pj *parsedJPEG,
	restartInterval uint16,
	mcuCols, mcuRows int,
	maxHS, maxVS int,
	dcDec [4]jpegHuffDecTable,
	acDec [4]jpegHuffDecTable,
	allowNonReconstruct bool,
	limits Limits,
) (jbrdScanMoreInfo, []bool, int, error) {
	var sm jbrdScanMoreInfo
	var padBits []bool
	br := &jpegBitReader{data: raw, pos: startPos}
	maxDCCat := uint8(11)
	maxACCat := 10
	maxDCVal := int32(2047)
	maxACVal := int32(1023)
	if pj.precision == 12 {
		maxDCCat = 15
		maxACCat = 14
		maxDCVal = 32767
		maxACVal = 16383
	}
	var mcuW, mcuH int
	if si.numComps == 1 {
		c := int(si.components[0].compIdx)
		cw := (pj.width*pj.hSamp[c] + maxHS - 1) / maxHS
		ch := (pj.height*pj.vSamp[c] + maxVS - 1) / maxVS
		mcuW = (cw + 7) / 8
		mcuH = (ch + 7) / 8
	} else {
		mcuW = mcuCols
		mcuH = mcuRows
	}
	ri := int(restartInterval)
	mcuIdx := 0
	rstCount := 0
	var lastDC [4]int32
	consumeRestart := func() error {
		padBits = append(padBits, br.consumePadBits()...)
		expected := uint8(0xD0 + (rstCount & 7))
		if br.hitMark != 0 {
			if br.hitMark != expected {
				return formatErrf("jpeg", "unexpected marker 0x%02x instead of RST%d", br.hitMark, rstCount&7)
			}
			if !allowNonReconstruct && br.pos-br.markPos != 2 {
				return unsupportedErr("jpeg", "padded restart marker cannot be reconstructed")
			}
			br.hitMark = 0
		} else {
			if br.pos >= len(raw) || raw[br.pos] != 0xFF {
				return formatErrf("jpeg", "missing expected RST%d marker", rstCount&7)
			}
			p := br.pos
			for p < len(raw) && raw[p] == 0xFF {
				p++
			}
			if p >= len(raw) || raw[p] != expected {
				return formatErrf("jpeg", "missing expected RST%d marker", rstCount&7)
			}
			if !allowNonReconstruct && p-br.pos != 1 {
				return unsupportedErr("jpeg", "padded restart marker cannot be reconstructed")
			}
			br.pos = p + 1
		}
		rstCount++
		lastDC = [4]int32{}
		return nil
	}
	if !pj.isProgressive || (si.ss == 0 && si.se == 63 && si.ah == 0 && si.al == 0) {
		dynamicRows := pj.height == 0 && allowNonReconstruct
		if pj.height == 0 && !dynamicRows {
			return sm, nil, 0, formatErr("jpeg", "zero height in JPEG scan")
		}
		blockIdx := uint32(0)
		stopDNL := false
		peekNonRSTMarker := func(allowNonOnesPad bool) bool {
			if br.hitMark != 0 {
				return !(br.hitMark >= 0xD0 && br.hitMark <= 0xD7)
			}
			remBits := br.nbits - br.fakeBits
			if br.pos >= len(raw) || raw[br.pos] != 0xFF || remBits >= 8 {
				return false
			}
			if !allowNonOnesPad && remBits > 0 && ((br.buf>>br.fakeBits)&((uint64(1)<<remBits)-1)) != ((uint64(1)<<remBits)-1) {
				return false
			}
			p := br.pos
			for p < len(raw) && raw[p] == 0xFF {
				p++
			}
			return p < len(raw) && raw[p] != 0x00 && !(raw[p] >= 0xD0 && raw[p] <= 0xD7)
		}
		for my := 0; dynamicRows || my < mcuH; my++ {
			if dynamicRows {
				if stopDNL || br.hitMark != 0 || peekNonRSTMarker(false) {
					break
				}
				var estH uint64
				if si.numComps > 1 {
					estH = uint64(my+1) * uint64(8*maxVS)
				} else {
					vs0 := uint64(max(1, pj.vSamp[si.components[0].compIdx]))
					estH = (uint64(my+1)*uint64(8*maxVS) + vs0 - 1) / vs0
				}
				if err := checkLimitsPixels(limits, uint64(pj.width), estH); err != nil {
					return sm, nil, 0, err
				}
				var needTotalBlk uint64
				for c := range pj.jd.numComp {
					needTotalBlk += uint64(len(pj.compCoeffs[c]))
				}
				for _, sc := range si.components {
					c := int(sc.compIdx)
					vs := 1
					if si.numComps > 1 {
						vs = pj.vSamp[c]
					}
					needBH := (my + 1) * vs
					if needBH > pj.compBlocksH[c] {
						needLen := uint64(pj.compBlocksW[c]) * uint64(needBH)
						if needLen > uint64(len(pj.compCoeffs[c])) {
							needTotalBlk += needLen - uint64(len(pj.compCoeffs[c]))
						}
					}
				}
				hiB, memBytes := bits.Mul64(needTotalBlk, 256)
				if hiB != 0 {
					memBytes = math.MaxUint64
				}
				if err := checkLimitsMemory(limits, memBytes, "JPEG DNL DCT coefficients"); err != nil {
					return sm, nil, 0, err
				}
				for _, sc := range si.components {
					c := int(sc.compIdx)
					vs := 1
					if si.numComps > 1 {
						vs = pj.vSamp[c]
					}
					needBH := (my + 1) * vs
					if needBH > pj.compBlocksH[c] {
						pj.compBlocksH[c] = needBH
						needLen := pj.compBlocksW[c] * needBH
						if cap(pj.compCoeffs[c]) >= needLen {
							oldLen := len(pj.compCoeffs[c])
							pj.compCoeffs[c] = pj.compCoeffs[c][:needLen]
							clear(pj.compCoeffs[c][oldLen:needLen])
						} else {
							newCap := max(needLen, max(cap(pj.compCoeffs[c])*2, pj.compBlocksW[c]*16))
							extraBlk := uint64(newCap - needLen)
							hiE, capBytes := bits.Mul64(needTotalBlk+extraBlk, 256)
							if hiE != 0 || checkLimitsMemory(limits, capBytes, "JPEG DNL DCT coefficients") != nil {
								newCap = needLen
							}
							grown := make([][64]int32, needLen, newCap)
							copy(grown, pj.compCoeffs[c])
							pj.compCoeffs[c] = grown
						}
					}
				}
			}
			for mx := range mcuW {
				for _, sc := range si.components {
					c := int(sc.compIdx)
					hs, vs := 1, 1
					if si.numComps > 1 {
						hs, vs = pj.hSamp[c], pj.vSamp[c]
					}
					dHt := &dcDec[sc.dcTblIdx]
					aHt := &acDec[sc.acTblIdx]
					cbw := pj.compBlocksW[c]
					cbh := pj.compBlocksH[c]
					for dy := range vs {
						by := min(my*vs+dy, cbh-1)
						for dx := range hs {
							bx := min(mx*hs+dx, cbw-1)
							blk := &pj.compCoeffs[c][by*cbw+bx]
							cat, err := br.decodeHuff(dHt)
							if err != nil {
								return sm, nil, 0, err
							}
							if cat > maxDCCat {
								return sm, nil, 0, formatErr("jpeg", "invalid DC category")
							}
							diff := jpegExtend(br.readBits(int(cat)), int(cat))
							lastDC[c] += diff
							if lastDC[c] < -maxDCVal || lastDC[c] > maxDCVal {
								return sm, nil, 0, formatErr("jpeg", "DC coefficient out of range")
							}
							blk[0] = lastDC[c]
							k := 1
							trailingZRL := uint32(0)
							for k < 64 {
								rs, err := br.decodeHuff(aHt)
								if err != nil {
									return sm, nil, 0, err
								}
								if rs == 0x00 {
									break
								}
								if rs == 0xF0 {
									k += 16
									if k > 64 {
										return sm, nil, 0, formatErr("jpeg", "AC ZRL index out of range")
									}
									trailingZRL++
									continue
								}
								trailingZRL = 0
								r := int(rs >> 4)
								s := int(rs & 0x0F)
								k += r
								if s == 0 || k >= 64 || s > maxACCat {
									return sm, nil, 0, formatErr("jpeg", "AC coefficient index out of range")
								}
								blk[jpegZigzag[k]] = jpegExtend(br.readBits(s), s)
								k++
							}
							if trailingZRL > 0 {
								sm.extraZeroRuns = append(sm.extraZeroRuns, jbrdExtraZeroRun{numRuns: trailingZRL, blockIdx: blockIdx})
							}
							blockIdx++
						}
					}
				}
				mcuIdx++
				if ri > 0 && mcuIdx%ri == 0 && (dynamicRows || mcuIdx < mcuW*mcuH) {
					if dynamicRows && peekNonRSTMarker(true) {
						stopDNL = true
						break
					}
					if err := consumeRestart(); err != nil {
						return sm, nil, 0, err
					}
				}
			}
			if dynamicRows && (stopDNL || br.hitMark != 0) {
				break
			}
		}
	} else if si.ss == 0 {
		for my := range mcuH {
			for mx := range mcuW {
				for _, sc := range si.components {
					c := int(sc.compIdx)
					hs, vs := 1, 1
					if si.numComps > 1 {
						hs, vs = pj.hSamp[c], pj.vSamp[c]
					}
					dHt := &dcDec[sc.dcTblIdx]
					cbw := pj.compBlocksW[c]
					cbh := pj.compBlocksH[c]
					for dy := range vs {
						by := min(my*vs+dy, cbh-1)
						for dx := range hs {
							bx := min(mx*hs+dx, cbw-1)
							blk := &pj.compCoeffs[c][by*cbw+bx]
							if si.ah == 0 {
								cat, err := br.decodeHuff(dHt)
								if err != nil {
									return sm, nil, 0, err
								}
								if cat > maxDCCat || (cat > 0 && int(cat)+int(si.al) > int(maxDCCat)+2) {
									return sm, nil, 0, formatErr("jpeg", "invalid progressive DC category")
								}
								diff := jpegExtend(br.readBits(int(cat)), int(cat))
								lastDC[c] += diff
								dcVal := lastDC[c] << si.al
								if dcVal < -maxDCVal || dcVal > maxDCVal {
									return sm, nil, 0, formatErr("jpeg", "progressive DC coefficient out of range")
								}
								blk[0] = dcVal
							} else {
								if br.readBits(1) != 0 {
									blk[0] |= 1 << si.al
									if blk[0] < -maxDCVal || blk[0] > maxDCVal {
										return sm, nil, 0, formatErr("jpeg", "progressive DC coefficient out of range")
									}
								}
							}
						}
					}
				}
				mcuIdx++
				if ri > 0 && mcuIdx%ri == 0 && mcuIdx < mcuW*mcuH {
					if err := consumeRestart(); err != nil {
						return sm, nil, 0, err
					}
				}
			}
		}
	} else {
		sc := si.components[0]
		c := int(sc.compIdx)
		aHt := &acDec[sc.acTblIdx]
		cbw := pj.compBlocksW[c]
		cbh := pj.compBlocksH[c]
		eobRun := 0
		eobWasMax := false
		blockIdx := uint32(0)
		eobEndedPrev := false
		for my := range mcuH {
			for mx := range mcuW {
				by := min(my, cbh-1)
				bx := min(mx, cbw-1)
				blk := &pj.compCoeffs[c][by*cbw+bx]
				if si.ah == 0 {
					if eobRun > 0 {
						eobRun--
						if eobRun == 0 {
							eobEndedPrev = !eobWasMax
						}
					} else {
						k := int(si.ss)
						trailingZRL := uint32(0)
						emittedNZ := false
						startedEOB := false
						for k <= int(si.se) {
							rs, err := br.decodeHuff(aHt)
							if err != nil {
								return sm, nil, 0, err
							}
							r := int(rs >> 4)
							s := int(rs & 0x0F)
							if s == 0 {
								if r == 15 {
									k += 16
									if k > int(si.se)+1 {
										return sm, nil, 0, formatErr("jpeg", "progressive AC ZRL index out of range")
									}
									trailingZRL++
									continue
								}
								runLen := (1 << r) + int(br.readBits(r))
								eobRun = runLen - 1
								eobWasMax = runLen == 0x7FFF
								startedEOB = true
								if !emittedNZ && trailingZRL == 0 && eobEndedPrev {
									sm.resetPoints = append(sm.resetPoints, blockIdx)
								}
								eobEndedPrev = !eobWasMax && eobRun == 0
								break
							}
							emittedNZ = true
							trailingZRL = 0
							k += r
							if k > int(si.se) || s > maxACCat || s+int(si.al) > maxACCat {
								return sm, nil, 0, formatErr("jpeg", "progressive AC index or category out of range")
							}
							blk[jpegZigzag[k]] = jpegExtend(br.readBits(s), s) << si.al
							k++
						}
						if trailingZRL > 0 {
							if trailingZRL > 4 && !allowNonReconstruct {
								return sm, nil, 0, unsupportedErr("jpeg", "trailing ZRL count exceeds jbrd limit")
							}
							sm.extraZeroRuns = append(sm.extraZeroRuns, jbrdExtraZeroRun{numRuns: trailingZRL, blockIdx: blockIdx})
						}
						if !startedEOB {
							eobEndedPrev = false
						}
					}
				} else {
					p1 := int32(1) << si.al
					m1 := -p1
					k := int(si.ss)
					if eobRun == 0 {
						trailingZRL := uint32(0)
						emittedNZ := false
						startedEOB := false
						for k <= int(si.se) {
							rs, err := br.decodeHuff(aHt)
							if err != nil {
								return sm, nil, 0, err
							}
							r := int(rs >> 4)
							s := int(rs & 0x0F)
							var newVal int32
							if s != 0 {
								if s != 1 {
									return sm, nil, 0, formatErr("jpeg", "invalid progressive refine symbol")
								}
								if br.readBits(1) != 0 {
									newVal = p1
								} else {
									newVal = m1
								}
								if newVal < -maxACVal || newVal > maxACVal {
									return sm, nil, 0, formatErr("jpeg", "progressive AC coefficient out of range")
								}
								emittedNZ = true
								trailingZRL = 0
							} else if r != 15 {
								runLen := (1 << r) + int(br.readBits(r))
								eobRun = runLen
								eobWasMax = runLen == 0x7FFF
								startedEOB = true
								if !emittedNZ && trailingZRL == 0 && eobEndedPrev {
									sm.resetPoints = append(sm.resetPoints, blockIdx)
								}
								eobEndedPrev = false
								break
							} else {
								trailingZRL++
							}
							placed := false
							for k <= int(si.se) {
								p := jpegZigzag[k]
								if blk[p] != 0 {
									if br.readBits(1) != 0 {
										if blk[p] > 0 {
											blk[p] += p1
										} else {
											blk[p] += m1
										}
										if blk[p] < -maxACVal || blk[p] > maxACVal {
											return sm, nil, 0, formatErr("jpeg", "progressive AC coefficient out of range")
										}
									}
								} else {
									if r == 0 {
										if s != 0 {
											blk[p] = newVal
										}
										k++
										placed = true
										break
									}
									r--
								}
								k++
							}
							if !placed {
								return sm, nil, 0, formatErr("jpeg", "progressive AC refine index out of range")
							}
						}
						if trailingZRL > 0 {
							if trailingZRL > 4 && !allowNonReconstruct {
								return sm, nil, 0, unsupportedErr("jpeg", "trailing ZRL count exceeds jbrd limit")
							}
							sm.extraZeroRuns = append(sm.extraZeroRuns, jbrdExtraZeroRun{numRuns: trailingZRL, blockIdx: blockIdx})
						}
						if !startedEOB {
							eobEndedPrev = false
						}
					}
					if eobRun > 0 {
						for ; k <= int(si.se); k++ {
							p := jpegZigzag[k]
							if blk[p] != 0 {
								if br.readBits(1) != 0 {
									if blk[p] > 0 {
										blk[p] += p1
									} else {
										blk[p] += m1
									}
									if blk[p] < -maxACVal || blk[p] > maxACVal {
										return sm, nil, 0, formatErr("jpeg", "progressive AC coefficient out of range")
									}
								}
							}
						}
						eobRun--
						if eobRun == 0 {
							eobEndedPrev = !eobWasMax
						}
					}
				}
				blockIdx++
				mcuIdx++
				if ri > 0 && mcuIdx%ri == 0 && mcuIdx < mcuW*mcuH {
					if eobRun > 0 {
						return sm, nil, 0, formatErr("jpeg", "EOB run crosses restart interval")
					}
					eobWasMax = false
					eobEndedPrev = false
					if err := consumeRestart(); err != nil {
						return sm, nil, 0, err
					}
				}
			}
		}
		if eobRun > 0 {
			return sm, nil, 0, formatErr("jpeg", "EOB run exceeds scan blocks")
		}
	}
	if br.overread {
		return sm, nil, 0, formatErr("jpeg", "truncated JPEG scan data")
	}
	padBits = append(padBits, br.consumePadBits()...)
	endPos := br.pos
	if br.hitMark != 0 {
		endPos = br.markPos
	}
	return sm, padBits, endPos, nil
}

// parseExifOrientation 从纯TIFF格式的Exif字节中解析IFD0内的Orientation标签
// 入参: exif 去除Exif头部后的TIFF字节切片
// 返回: Orientation 解析到的图像方向（无效或缺失时返回OrientationIdentity）
func parseExifOrientation(exif []byte) Orientation {
	if len(exif) < 8 {
		return OrientationIdentity
	}
	var order binary.ByteOrder
	switch string(exif[:2]) {
	case "II":
		order = binary.LittleEndian
	case "MM":
		order = binary.BigEndian
	default:
		return OrientationIdentity
	}
	if order.Uint16(exif[2:4]) != 42 {
		return OrientationIdentity
	}
	ifdOff := uint64(order.Uint32(exif[4:8]))
	if ifdOff+2 > uint64(len(exif)) {
		return OrientationIdentity
	}
	numEntries := int(order.Uint16(exif[ifdOff : ifdOff+2]))
	base := ifdOff + 2
	for i := range numEntries {
		off := base + uint64(i)*12
		if off+12 > uint64(len(exif)) {
			break
		}
		tag := order.Uint16(exif[off : off+2])
		if tag != 0x0112 {
			continue
		}
		typ := order.Uint16(exif[off+2 : off+4])
		cnt := order.Uint32(exif[off+4 : off+8])
		if typ == 3 && cnt == 1 {
			val := order.Uint16(exif[off+8 : off+10])
			if val >= 1 && val <= 8 {
				return Orientation(val)
			}
		}
		break
	}
	return OrientationIdentity
}

// ReconstructJPEG 从包含jbrd盒的JXL容器比特级无损重建原始JPEG并写入w
// 入参: ctx 控制取消的Context, w 输出目标写入器
// 返回: error 重建、状态或写入错误
func (d *Decoder) ReconstructJPEG(ctx context.Context, w io.Writer) error {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return err
	}
	if w == nil {
		return formatErr("jbrd", "nil writer")
	}
	if d == nil {
		return ErrClosed
	}
	d.mu.Lock()
	if d.closed {
		d.mu.Unlock()
		return ErrClosed
	}
	pc := d.container
	hdr := d.header
	start := d.framesStart
	opts := d.opts
	d.mu.Unlock()
	jpg, err := reconstructJPEGBytes(ctx, pc, hdr, start, opts)
	if err != nil {
		return err
	}
	_, err = w.Write(jpg)
	return err
}

// writeBits 按高位优先向JPEG熵编码流写入指定位宽的比特并执行0xFF00字节填充
// 入参: val 待写入的无符号整数值, n 写入比特位数
func (w *jpegBitWriter) writeBits(val uint32, n int) {
	if n == 0 {
		return
	}
	w.buf = (w.buf << n) | uint64(val&((uint32(1)<<n)-1))
	w.nbits += n
	for w.nbits >= 8 {
		w.nbits -= 8
		b := byte(w.buf >> w.nbits)
		w.out.WriteByte(b)
		if b == 0xFF {
			w.out.WriteByte(0x00)
		}
	}
}

// flushByte 使用预设填充位或1比特补齐当前未满字节并刷新输出到JPEG熵编码流
// 返回: error 预设填充位不足时返回的格式错误
func (w *jpegBitWriter) flushByte() error {
	if w.nbits == 0 {
		return nil
	}
	need := 8 - w.nbits
	for range need {
		var bit uint32 = 1
		if w.hasPadding {
			if w.padPos >= len(w.padBits) {
				return formatErr("jbrd", "padding bits exhausted")
			}
			if w.padBits[w.padPos] {
				bit = 1
			} else {
				bit = 0
			}
			w.padPos++
		}
		w.writeBits(bit, 1)
	}
	return nil
}

// nextByte 读取下一个JPEG熵编码数据字节并处理0xFF00转义与标记终止
// 返回: byte 读取到的有效数据字节, bool 是否成功读取到数据字节
func (r *jpegBitReader) nextByte() (byte, bool) {
	if r.hitMark != 0 || r.pos >= len(r.data) {
		return 0, false
	}
	b := r.data[r.pos]
	r.pos++
	if b != 0xFF {
		return b, true
	}
	ffStart := r.pos - 1
	for r.pos < len(r.data) && r.data[r.pos] == 0xFF {
		r.pos++
	}
	if r.pos >= len(r.data) {
		r.hitMark = 0xD9
		r.markPos = ffStart
		return 0, false
	}
	nb := r.data[r.pos]
	r.pos++
	if nb == 0x00 {
		if r.pos-ffStart > 2 {
			r.overread = true
			return 0, false
		}
		return 0xFF, true
	}
	r.hitMark = nb
	r.markPos = ffStart
	return 0, false
}

// fill 向位缓冲补充字节直至可用位数不少于指定值
// 入参: n 所需的最小可用比特位数
func (r *jpegBitReader) fill(n int) {
	for r.nbits < n {
		b, ok := r.nextByte()
		if !ok {
			r.buf = (r.buf << 8) | 0xFF
			r.nbits += 8
			r.fakeBits += 8
			continue
		}
		r.buf = (r.buf << 8) | uint64(b)
		r.nbits += 8
	}
}

// readBits 按高位优先从JPEG熵编码位流读取指定位宽的无符号整数
// 入参: n 读取的比特位数
// 返回: uint32 读取到的无符号整数值
func (r *jpegBitReader) readBits(n int) uint32 {
	if n == 0 {
		return 0
	}
	r.fill(n)
	r.nbits -= n
	if r.nbits < r.fakeBits {
		r.fakeBits = r.nbits
		r.overread = true
	}
	return uint32((r.buf >> r.nbits) & ((uint64(1) << n) - 1))
}

// decodeHuff 使用指定规范哈夫曼解码表从JPEG位流解码单个符号
// 入参: t 哈夫曼解码表指针
// 返回: uint8 解码得到的符号值, error 查表或无效码字错误
func (r *jpegBitReader) decodeHuff(t *jpegHuffDecTable) (uint8, error) {
	if !t.valid {
		return 0, formatErr("jpeg", "undefined huffman table")
	}
	code := int32(0)
	for l := 1; l <= 16; l++ {
		code = (code << 1) | int32(r.readBits(1))
		if code <= t.maxCode[l] {
			idx := t.valPtr[l] + (code - t.minCode[l])
			if int(idx) >= len(t.values) {
				return 0, formatErr("jpeg", "huffman symbol index out of bounds")
			}
			return t.values[idx], nil
		}
	}
	return 0, formatErr("jpeg", "invalid huffman code")
}

// consumePadBits 取出当前位缓冲中剩余的字节对齐填充比特用于比特级重建记录
// 返回: []bool 按高位到低位排列的填充比特切片
func (r *jpegBitReader) consumePadBits() []bool {
	realBits := r.nbits - r.fakeBits
	var bitsOut []bool
	for i := realBits - 1; i >= 0; i-- {
		shift := r.fakeBits + i
		bitsOut = append(bitsOut, ((r.buf>>shift)&1) != 0)
	}
	r.nbits = 0
	r.fakeBits = 0
	r.buf = 0
	return bitsOut
}
