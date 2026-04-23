package viterbi

import (
	"math"

	"github.com/vinaayakha/piiGo/internal/config"
	"github.com/vinaayakha/piiGo/internal/labels"
)

const negInf = float32(-1e9)

// Decoder runs constrained Viterbi over per-token log-probabilities.
type Decoder struct {
	numClasses      int
	startScores     []float32
	endScores       []float32
	transitionScore []float32 // flat [numClasses * numClasses], row = prev, col = next
}

// New builds a decoder from label info and calibration biases.
func New(info *labels.LabelInfo, biases config.ViterbiBiases) *Decoder {
	n := info.NumTokenClasses
	d := &Decoder{
		numClasses:      n,
		startScores:     make([]float32, n),
		endScores:       make([]float32, n),
		transitionScore: make([]float32, n*n),
	}
	for i := range d.startScores {
		d.startScores[i] = negInf
		d.endScores[i] = negInf
	}
	for i := range d.transitionScore {
		d.transitionScore[i] = negInf
	}

	bgTok := info.BackgroundTokenLabel
	bgSpan := info.BackgroundSpanLabel
	boundary := info.TokenBoundaryTag
	toSpan := info.TokenToSpanLabel

	for idx := 0; idx < n; idx++ {
		tag := boundary[idx]
		if tag == "B" || tag == "S" || idx == bgTok {
			d.startScores[idx] = 0
		}
		if tag == "E" || tag == "S" || idx == bgTok {
			d.endScores[idx] = 0
		}
		span := toSpan[idx]
		for next := 0; next < n; next++ {
			nextTag := boundary[next]
			nextSpan := toSpan[next]
			if !isValidTransition(tag, span, nextTag, nextSpan, bgTok, bgSpan, next) {
				continue
			}
			d.transitionScore[idx*n+next] = transitionBias(tag, span, nextTag, nextSpan, bgSpan, biases)
		}
	}
	return d
}

func isValidTransition(prevTag string, prevSpan int, nextTag string, nextSpan int, bgTok, bgSpan, nextIdx int) bool {
	nextIsBg := nextSpan == bgSpan || nextIdx == bgTok
	if prevTag == "" && !nextIsBg {
		// previous is background (empty tag only used for bg token)
		return nextTag == "B" || nextTag == "S"
	}
	// For token classes other than bg, prevTag always set. If bg token, prevTag == "".
	prevIsBg := prevSpan == bgSpan
	if prevIsBg || prevTag == "E" || prevTag == "S" {
		return nextIsBg || nextTag == "B" || nextTag == "S"
	}
	if prevTag == "B" || prevTag == "I" {
		return prevSpan == nextSpan && (nextTag == "I" || nextTag == "E")
	}
	return false
}

func transitionBias(prevTag string, prevSpan int, nextTag string, nextSpan int, bgSpan int, b config.ViterbiBiases) float32 {
	nextIsBg := nextSpan == bgSpan
	prevIsBg := prevSpan == bgSpan
	if prevIsBg {
		if nextIsBg {
			return b["transition_bias_background_stay"]
		}
		return b["transition_bias_background_to_start"]
	}
	if prevTag == "B" || prevTag == "I" {
		if nextTag == "I" {
			return b["transition_bias_inside_to_continue"]
		}
		return b["transition_bias_inside_to_end"]
	}
	if nextIsBg {
		return b["transition_bias_end_to_background"]
	}
	return b["transition_bias_end_to_start"]
}

// Decode returns the best label sequence for the given flat [seqLen*numClasses]
// log-probability matrix. Falls back to argmax if no finite path exists.
func (d *Decoder) Decode(logprobs []float32, seqLen int) []int {
	if seqLen == 0 {
		return nil
	}
	n := d.numClasses
	if len(logprobs) != seqLen*n {
		return argmaxRows(logprobs, seqLen, n)
	}

	scores := make([]float32, n)
	for c := 0; c < n; c++ {
		scores[c] = logprobs[c] + d.startScores[c]
	}

	backpointers := make([]int32, (seqLen-1)*n)
	next := make([]float32, n)

	for t := 1; t < seqLen; t++ {
		base := t * n
		for c := 0; c < n; c++ {
			best := negInf
			bestPrev := int32(0)
			for p := 0; p < n; p++ {
				s := scores[p] + d.transitionScore[p*n+c]
				if s > best {
					best = s
					bestPrev = int32(p)
				}
			}
			next[c] = best + logprobs[base+c]
			backpointers[(t-1)*n+c] = bestPrev
		}
		scores, next = next, scores
	}

	anyFinite := false
	for _, s := range scores {
		if !math.IsInf(float64(s), 0) && s > negInf/2 {
			anyFinite = true
			break
		}
	}
	if !anyFinite {
		return argmaxRows(logprobs, seqLen, n)
	}

	best := negInf
	last := 0
	for c := 0; c < n; c++ {
		s := scores[c] + d.endScores[c]
		if s > best {
			best = s
			last = c
		}
	}

	path := make([]int, seqLen)
	path[seqLen-1] = last
	for t := seqLen - 2; t >= 0; t-- {
		last = int(backpointers[t*n+last])
		path[t] = last
	}
	return path
}

func argmaxRows(logits []float32, seqLen, n int) []int {
	out := make([]int, seqLen)
	for t := 0; t < seqLen; t++ {
		base := t * n
		bestIdx := 0
		best := logits[base]
		for c := 1; c < n; c++ {
			if logits[base+c] > best {
				best = logits[base+c]
				bestIdx = c
			}
		}
		out[t] = bestIdx
	}
	return out
}
