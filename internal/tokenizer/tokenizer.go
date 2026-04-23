package tokenizer

import (
	"fmt"

	"github.com/pkoukk/tiktoken-go"
)

// Tokenizer wraps tiktoken-go with helpers needed by the privacy filter.
type Tokenizer struct {
	enc *tiktoken.Tiktoken
}

// New returns a tokenizer for the given encoding name (e.g. "o200k_base").
func New(encodingName string) (*Tokenizer, error) {
	enc, err := tiktoken.GetEncoding(encodingName)
	if err != nil {
		return nil, fmt.Errorf("load encoding %q: %w", encodingName, err)
	}
	return &Tokenizer{enc: enc}, nil
}

// Encode returns token ids with all special tokens treated as regular tokens,
// matching Python's allowed_special="all" behavior.
func (t *Tokenizer) Encode(text string) []int {
	return t.enc.Encode(text, []string{"all"}, nil)
}

// TokenByteLens returns the UTF-8 byte length of each token when decoded
// individually. This is an approximation of tiktoken's decode_single_token_bytes
// and may emit replacement characters for tokens that split a codepoint.
// For typical PII text (ASCII-heavy) the concatenation round-trips exactly.
func (t *Tokenizer) TokenByteLens(tokenIDs []int) []int {
	out := make([]int, len(tokenIDs))
	for i, id := range tokenIDs {
		s := t.enc.Decode([]int{id})
		out[i] = len(s)
	}
	return out
}

// DecodeAll returns the full decoded string for all token ids.
func (t *Tokenizer) DecodeAll(tokenIDs []int) string {
	return t.enc.Decode(tokenIDs)
}
