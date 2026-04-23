package config

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

const modelType = "privacy_filter"

var viterbiBiasKeys = []string{
	"transition_bias_background_stay",
	"transition_bias_background_to_start",
	"transition_bias_inside_to_continue",
	"transition_bias_inside_to_end",
	"transition_bias_end_to_background",
	"transition_bias_end_to_start",
}

type ModelConfig struct {
	ModelType                    string  `json:"model_type"`
	Encoding                     string  `json:"encoding"`
	NumLabels                    int     `json:"num_labels"`
	DefaultNCtx                  int     `json:"default_n_ctx"`
	BidirectionalLeftContext     int     `json:"bidirectional_left_context"`
	BidirectionalRightContext    int     `json:"bidirectional_right_context"`
	SlidingWindow                int     `json:"sliding_window"`
	NumHiddenLayers              int     `json:"num_hidden_layers"`
	HiddenSize                   int     `json:"hidden_size"`
	NumAttentionHeads            int     `json:"num_attention_heads"`
	VocabSize                    int     `json:"vocab_size"`
}

type ViterbiBiases map[string]float32

// Load reads model config and viterbi calibration from artifacts dir.
// Returns config, viterbi biases (zero map if file missing), encoding name.
func Load(dir string) (*ModelConfig, ViterbiBiases, string, error) {
	cfgPath := filepath.Join(dir, "config.json")
	raw, err := os.ReadFile(cfgPath)
	if err != nil {
		return nil, nil, "", fmt.Errorf("read %s: %w", cfgPath, err)
	}
	var cfg ModelConfig
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, nil, "", fmt.Errorf("parse %s: %w", cfgPath, err)
	}
	if cfg.ModelType != modelType {
		return nil, nil, "", fmt.Errorf("model_type %q != %q", cfg.ModelType, modelType)
	}
	if cfg.NumLabels != 33 {
		return nil, nil, "", fmt.Errorf("num_labels=%d, expected 33", cfg.NumLabels)
	}
	if cfg.DefaultNCtx <= 0 {
		return nil, nil, "", fmt.Errorf("default_n_ctx=%d invalid", cfg.DefaultNCtx)
	}
	if cfg.BidirectionalLeftContext != cfg.BidirectionalRightContext {
		return nil, nil, "", fmt.Errorf("bidirectional context asymmetric")
	}
	encoding := strings.TrimSpace(cfg.Encoding)
	if encoding == "" {
		// fallback: encoding.txt
		if b, err := os.ReadFile(filepath.Join(dir, "encoding.txt")); err == nil {
			encoding = strings.TrimSpace(string(b))
		}
	}
	if encoding == "" {
		return nil, nil, "", fmt.Errorf("encoding name missing")
	}

	biases := loadViterbi(filepath.Join(dir, "viterbi_calibration.json"))
	return &cfg, biases, encoding, nil
}

func loadViterbi(path string) ViterbiBiases {
	out := make(ViterbiBiases, len(viterbiBiasKeys))
	for _, k := range viterbiBiasKeys {
		out[k] = 0
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return out
	}
	var payload map[string]json.RawMessage
	if err := json.Unmarshal(raw, &payload); err != nil {
		return out
	}
	target := payload
	if opsRaw, ok := payload["operating_points"]; ok {
		var ops map[string]json.RawMessage
		if err := json.Unmarshal(opsRaw, &ops); err == nil {
			if preset, ok := ops["default"]; ok {
				var entry map[string]json.RawMessage
				if err := json.Unmarshal(preset, &entry); err == nil {
					if b, ok := entry["biases"]; ok {
						var biases map[string]float32
						if err := json.Unmarshal(b, &biases); err == nil {
							for k, v := range biases {
								out[k] = v
							}
							return out
						}
					}
				}
			}
		}
	}
	for _, k := range viterbiBiasKeys {
		if v, ok := target[k]; ok {
			var f float32
			if err := json.Unmarshal(v, &f); err == nil {
				out[k] = f
			}
		}
	}
	return out
}

// BiasKeys returns canonical bias key list in order.
func BiasKeys() []string {
	return append([]string(nil), viterbiBiasKeys...)
}
