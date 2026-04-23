package spans

import (
	"sort"
	"unicode"
	"unicode/utf8"

	"github.com/vinaayakha/piiGo/internal/labels"
)

// TokenSpan: (spanLabel, tokenStart, tokenEnd) — tokenEnd exclusive.
type TokenSpan struct {
	Label int
	Start int
	End   int
}

// CharSpan: character-offset span (label, charStart, charEnd).
type CharSpan struct {
	Label int
	Start int
	End   int
}

// LabelsToSpans converts per-token label ids to token-level spans, mirroring
// the Python labels_to_spans() state machine. labelByIdx keys must form a
// contiguous range starting at 0 (normal case: one per token).
func LabelsToSpans(labelByIdx []int, info *labels.LabelInfo) []TokenSpan {
	out := make([]TokenSpan, 0, 8)
	currentLabel := -1
	startIdx := -1
	prevIdx := -1
	bgSpan := info.BackgroundSpanLabel

	flush := func(endExclusive int) {
		if currentLabel >= 0 && startIdx >= 0 {
			out = append(out, TokenSpan{currentLabel, startIdx, endExclusive})
		}
		currentLabel = -1
		startIdx = -1
	}

	idxs := make([]int, 0, len(labelByIdx))
	for i := range labelByIdx {
		idxs = append(idxs, i)
	}
	sort.Ints(idxs)

	for _, tokenIdx := range idxs {
		labelID := labelByIdx[tokenIdx]
		spanLabel, okSpan := info.TokenToSpanLabel[labelID]
		boundaryTag := info.TokenBoundaryTag[labelID]

		if prevIdx >= 0 && tokenIdx != prevIdx+1 {
			flush(prevIdx + 1)
		}

		if !okSpan {
			prevIdx = tokenIdx
			continue
		}

		if spanLabel == bgSpan {
			flush(tokenIdx)
			prevIdx = tokenIdx
			continue
		}

		switch boundaryTag {
		case "S":
			if currentLabel >= 0 && startIdx >= 0 && prevIdx >= 0 {
				out = append(out, TokenSpan{currentLabel, startIdx, prevIdx + 1})
			}
			out = append(out, TokenSpan{spanLabel, tokenIdx, tokenIdx + 1})
			currentLabel = -1
			startIdx = -1
		case "B":
			if currentLabel >= 0 && startIdx >= 0 && prevIdx >= 0 {
				out = append(out, TokenSpan{currentLabel, startIdx, prevIdx + 1})
			}
			currentLabel = spanLabel
			startIdx = tokenIdx
		case "I":
			if currentLabel < 0 || currentLabel != spanLabel {
				if currentLabel >= 0 && startIdx >= 0 && prevIdx >= 0 {
					out = append(out, TokenSpan{currentLabel, startIdx, prevIdx + 1})
				}
				currentLabel = spanLabel
				startIdx = tokenIdx
			}
		case "E":
			if currentLabel < 0 || currentLabel != spanLabel || startIdx < 0 {
				if currentLabel >= 0 && startIdx >= 0 && prevIdx >= 0 {
					out = append(out, TokenSpan{currentLabel, startIdx, prevIdx + 1})
				}
				out = append(out, TokenSpan{spanLabel, tokenIdx, tokenIdx + 1})
				currentLabel = -1
				startIdx = -1
			} else {
				out = append(out, TokenSpan{currentLabel, startIdx, tokenIdx + 1})
				currentLabel = -1
				startIdx = -1
			}
		default:
			flush(prevIdx + 1)
		}
		prevIdx = tokenIdx
	}
	if currentLabel >= 0 && startIdx >= 0 && prevIdx >= 0 {
		out = append(out, TokenSpan{currentLabel, startIdx, prevIdx + 1})
	}
	return out
}

// TokenSpansToCharSpans maps token-index ranges to character-index ranges
// using per-token char start/end arrays (aligned so charEnds[i] is exclusive).
func TokenSpansToCharSpans(tokenSpans []TokenSpan, charStarts, charEnds []int) []CharSpan {
	out := make([]CharSpan, 0, len(tokenSpans))
	numTokens := len(charStarts)
	for _, s := range tokenSpans {
		if !(s.Start >= 0 && s.Start < s.End && s.End <= numTokens) {
			continue
		}
		cs := charStarts[s.Start]
		ce := charEnds[s.End-1]
		if ce <= cs {
			continue
		}
		out = append(out, CharSpan{s.Label, cs, ce})
	}
	return out
}

// TrimWhitespace shrinks each span to exclude leading/trailing whitespace.
// Indices are rune positions into text (decoded). Text passed in must be
// the same string whose rune layout was used to build the char offsets.
func TrimWhitespace(spans []CharSpan, text string) []CharSpan {
	runes := []rune(text)
	out := make([]CharSpan, 0, len(spans))
	for _, s := range spans {
		start, end := s.Start, s.End
		if !(start >= 0 && start < end && end <= len(runes)) {
			continue
		}
		for start < end && unicode.IsSpace(runes[start]) {
			start++
		}
		for end > start && unicode.IsSpace(runes[end-1]) {
			end--
		}
		if end > start {
			out = append(out, CharSpan{s.Label, start, end})
		}
	}
	return out
}

// BuildCharOffsets builds per-token (char_start, char_end) arrays by matching
// each token's decoded-byte length against the cumulative UTF-8 byte layout
// of the decoded text.
func BuildCharOffsets(tokenByteLens []int, decodedText string) (charStarts, charEnds []int, ok bool) {
	textBytes := []byte(decodedText)
	// Build rune start byte positions.
	runeByteStart := make([]int, 0, len(decodedText))
	runeByteEnd := make([]int, 0, len(decodedText))
	byteCursor := 0
	for byteCursor < len(textBytes) {
		_, size := utf8.DecodeRune(textBytes[byteCursor:])
		runeByteStart = append(runeByteStart, byteCursor)
		byteCursor += size
		runeByteEnd = append(runeByteEnd, byteCursor)
	}

	charStarts = make([]int, len(tokenByteLens))
	charEnds = make([]int, len(tokenByteLens))
	tokenByteCursor := 0
	for i, n := 0, len(tokenByteLens); i < n; i++ {
		tbStart := tokenByteCursor
		tbEnd := tbStart + tokenByteLens[i]
		tokenByteCursor = tbEnd

		sIdx := upperBoundInt(runeByteEnd, tbStart)
		eIdx := lowerBoundInt(runeByteStart, tbEnd)
		if eIdx < sIdx {
			eIdx = sIdx
		}
		charStarts[i] = sIdx
		charEnds[i] = eIdx
	}
	if len(charEnds) > 0 && charEnds[len(charEnds)-1] != len(runeByteStart) {
		return charStarts, charEnds, false
	}
	return charStarts, charEnds, true
}

// upperBoundInt: index of first element > v (Python bisect_right).
func upperBoundInt(arr []int, v int) int {
	return sort.Search(len(arr), func(i int) bool { return arr[i] > v })
}

// lowerBoundInt: index of first element >= v (Python bisect_left).
func lowerBoundInt(arr []int, v int) int {
	return sort.Search(len(arr), func(i int) bool { return arr[i] >= v })
}
