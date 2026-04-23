package ortmodel

import (
	"fmt"
	"math"
	"sync"

	ort "github.com/yalue/onnxruntime_go"
)

var (
	initMu   sync.Mutex
	initDone bool
)

// EnsureInit loads the onnxruntime shared library and initializes the env.
// Safe to call multiple times. libPath may be empty to use the OS default
// search path (ORT must be discoverable by the dynamic loader).
func EnsureInit(libPath string) error {
	initMu.Lock()
	defer initMu.Unlock()
	if initDone {
		return nil
	}
	if libPath != "" {
		ort.SetSharedLibraryPath(libPath)
	}
	if err := ort.InitializeEnvironment(); err != nil {
		return fmt.Errorf("init onnxruntime: %w", err)
	}
	initDone = true
	return nil
}

// Session wraps a dynamic-shape ONNX session for the privacy filter model.
type Session struct {
	session   *ort.DynamicAdvancedSession
	numLabels int
}

// New opens an ONNX model file and prepares it for inference.
func New(modelPath string, numLabels int) (*Session, error) {
	sess, err := ort.NewDynamicAdvancedSession(
		modelPath,
		[]string{"tokens"},
		[]string{"logits"},
		nil,
	)
	if err != nil {
		return nil, fmt.Errorf("open onnx %q: %w", modelPath, err)
	}
	return &Session{session: sess, numLabels: numLabels}, nil
}

// Close releases session resources.
func (s *Session) Close() error {
	if s == nil || s.session == nil {
		return nil
	}
	return s.session.Destroy()
}

// Run executes inference for one token window and returns per-token
// log-softmax probabilities as a flat [seqLen*numLabels] float32 slice.
func (s *Session) Run(tokenIDs []int32) ([]float32, error) {
	seqLen := len(tokenIDs)
	if seqLen == 0 {
		return nil, nil
	}
	inShape := ort.NewShape(int64(seqLen))
	inTensor, err := ort.NewTensor(inShape, tokenIDs)
	if err != nil {
		return nil, fmt.Errorf("create input tensor: %w", err)
	}
	defer inTensor.Destroy()

	outShape := ort.NewShape(int64(seqLen), int64(s.numLabels))
	outTensor, err := ort.NewEmptyTensor[float32](outShape)
	if err != nil {
		return nil, fmt.Errorf("create output tensor: %w", err)
	}
	defer outTensor.Destroy()

	if err := s.session.Run(
		[]ort.Value{inTensor},
		[]ort.Value{outTensor},
	); err != nil {
		return nil, fmt.Errorf("onnx run: %w", err)
	}

	logits := outTensor.GetData()
	out := make([]float32, len(logits))
	// row-wise log_softmax
	for t := 0; t < seqLen; t++ {
		base := t * s.numLabels
		row := logits[base : base+s.numLabels]
		maxV := row[0]
		for _, v := range row[1:] {
			if v > maxV {
				maxV = v
			}
		}
		var sum float64
		for _, v := range row {
			sum += math.Exp(float64(v - maxV))
		}
		logSum := float32(math.Log(sum)) + maxV
		for i, v := range row {
			out[base+i] = v - logSum
		}
	}
	return out, nil
}
