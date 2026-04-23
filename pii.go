// Package pii provides a Go client for the openai/privacy-filter model,
// running inference on CPU via ONNX Runtime.
//
// Usage:
//
//	f, err := pii.New(pii.Config{
//	    ArtifactsDir: "./artifacts",
//	    ORTLibPath:   "/opt/homebrew/lib/libonnxruntime.dylib",
//	})
//	if err != nil { panic(err) }
//	defer f.Close()
//
//	r, _ := f.Predict("Email me at alice@example.com")
//	for _, e := range r.Entities {
//	    fmt.Println(e.Label, r.Text[e.Start:e.End])
//	}
package pii

import (
	"fmt"
	"os"
	"path/filepath"

	"github.com/vinaayakha/piiGo/internal/config"
	"github.com/vinaayakha/piiGo/internal/labels"
	"github.com/vinaayakha/piiGo/internal/ortmodel"
	"github.com/vinaayakha/piiGo/internal/spans"
	"github.com/vinaayakha/piiGo/internal/tokenizer"
	"github.com/vinaayakha/piiGo/internal/viterbi"
)

// Entity describes one detected span.
type Entity struct {
	Label string // e.g. "private_email"
	Start int    // inclusive rune offset
	End   int    // exclusive rune offset
}

// Result is the output of Predict.
type Result struct {
	Text     string
	Entities []Entity
}

// Config controls Filter construction.
type Config struct {
	// ArtifactsDir holds privacy_filter.onnx, config.json, viterbi_calibration.json,
	// encoding.txt (produced by scripts/export_onnx.py).
	ArtifactsDir string
	// ORTLibPath is the path to libonnxruntime.{so,dylib,dll}. If empty, the
	// env var PIIGO_ORT_LIB is used, then the OS dynamic-loader default.
	ORTLibPath string
}

// Filter is the main entry point. Safe for concurrent Predict calls.
type Filter struct {
	tokenizer *tokenizer.Tokenizer
	session   *ortmodel.Session
	decoder   *viterbi.Decoder
	labels    *labels.LabelInfo
	nCtx      int
	numLabels int
}

// New loads artifacts and returns a ready-to-use Filter.
func New(cfg Config) (*Filter, error) {
	if cfg.ArtifactsDir == "" {
		return nil, fmt.Errorf("ArtifactsDir required")
	}
	modelCfg, biases, encoding, err := config.Load(cfg.ArtifactsDir)
	if err != nil {
		return nil, err
	}
	info, err := labels.Build()
	if err != nil {
		return nil, err
	}

	libPath := cfg.ORTLibPath
	if libPath == "" {
		libPath = os.Getenv("PIIGO_ORT_LIB")
	}
	if err := ortmodel.EnsureInit(libPath); err != nil {
		return nil, err
	}

	modelPath := filepath.Join(cfg.ArtifactsDir, "privacy_filter.onnx")
	session, err := ortmodel.New(modelPath, modelCfg.NumLabels)
	if err != nil {
		return nil, err
	}
	tok, err := tokenizer.New(encoding)
	if err != nil {
		session.Close()
		return nil, err
	}
	decoder := viterbi.New(info, biases)

	return &Filter{
		tokenizer: tok,
		session:   session,
		decoder:   decoder,
		labels:    info,
		nCtx:      modelCfg.DefaultNCtx,
		numLabels: modelCfg.NumLabels,
	}, nil
}

// Close releases the ONNX session.
func (f *Filter) Close() error {
	if f == nil {
		return nil
	}
	return f.session.Close()
}

// Predict runs PII detection on text.
func (f *Filter) Predict(text string) (*Result, error) {
	if text == "" {
		return &Result{Text: "", Entities: nil}, nil
	}
	tokenIDs := f.tokenizer.Encode(text)
	if len(tokenIDs) == 0 {
		return &Result{Text: text, Entities: nil}, nil
	}

	allLogprobs := make([]float32, 0, len(tokenIDs)*f.numLabels)
	for start := 0; start < len(tokenIDs); start += f.nCtx {
		end := start + f.nCtx
		if end > len(tokenIDs) {
			end = len(tokenIDs)
		}
		window := toInt32(tokenIDs[start:end])
		lp, err := f.session.Run(window)
		if err != nil {
			return nil, err
		}
		allLogprobs = append(allLogprobs, lp...)
	}

	path := f.decoder.Decode(allLogprobs, len(tokenIDs))
	tokenSpans := spans.LabelsToSpans(path, f.labels)

	tokenByteLens := f.tokenizer.TokenByteLens(tokenIDs)
	decoded := f.tokenizer.DecodeAll(tokenIDs)

	charStarts, charEnds, ok := spans.BuildCharOffsets(tokenByteLens, decoded)
	if !ok {
		// Mismatch (rare: multi-token codepoint). Still proceed with best effort.
	}

	charSpans := spans.TokenSpansToCharSpans(tokenSpans, charStarts, charEnds)

	source := decoded
	if decoded == text {
		source = text
	}
	charSpans = spans.TrimWhitespace(charSpans, source)

	entities := make([]Entity, 0, len(charSpans))
	for _, s := range charSpans {
		if s.Label < 0 || s.Label >= len(f.labels.SpanClassNames) {
			continue
		}
		entities = append(entities, Entity{
			Label: f.labels.SpanClassNames[s.Label],
			Start: s.Start,
			End:   s.End,
		})
	}

	return &Result{Text: source, Entities: entities}, nil
}

func toInt32(xs []int) []int32 {
	out := make([]int32, len(xs))
	for i, v := range xs {
		out[i] = int32(v)
	}
	return out
}
