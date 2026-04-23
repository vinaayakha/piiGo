package labels

import "fmt"

const BackgroundLabel = "O"

var (
	BoundaryPrefixes = []string{"B", "I", "E", "S"}
	SpanClassNames   = []string{
		BackgroundLabel,
		"account_number",
		"private_address",
		"private_date",
		"private_email",
		"private_person",
		"private_phone",
		"private_url",
		"secret",
	}
)

// LabelInfo holds derived label lookups matching the Python runtime.
type LabelInfo struct {
	SpanClassNames       []string
	SpanLabelLookup      map[string]int
	TokenToSpanLabel     map[int]int
	TokenBoundaryTag     map[int]string // "" = background
	BackgroundTokenLabel int
	BackgroundSpanLabel  int
	NumTokenClasses      int
	NERClassNames        []string
}

// Build constructs the NER label space from the span classes.
// Layout: idx 0 = O, then for each non-O span class (in order) four boundary
// classes B/I/E/S, matching the Python tuple comprehension.
func Build() (*LabelInfo, error) {
	ner := []string{BackgroundLabel}
	for _, base := range SpanClassNames {
		if base == BackgroundLabel {
			continue
		}
		for _, p := range BoundaryPrefixes {
			ner = append(ner, fmt.Sprintf("%s-%s", p, base))
		}
	}

	spanLookup := map[string]int{BackgroundLabel: 0}
	spanNames := []string{BackgroundLabel}
	tokenToSpan := make(map[int]int, len(ner))
	tokenBoundary := make(map[int]string, len(ner))
	bgIdx := -1

	for idx, name := range ner {
		if name == BackgroundLabel {
			bgIdx = idx
			tokenToSpan[idx] = spanLookup[BackgroundLabel]
			tokenBoundary[idx] = ""
			continue
		}
		var boundary, base string
		for i := 0; i < len(name); i++ {
			if name[i] == '-' {
				boundary = name[:i]
				base = name[i+1:]
				break
			}
		}
		if boundary == "" || base == "" {
			return nil, fmt.Errorf("bad label name %q", name)
		}
		sIdx, ok := spanLookup[base]
		if !ok {
			sIdx = len(spanNames)
			spanNames = append(spanNames, base)
			spanLookup[base] = sIdx
		}
		tokenToSpan[idx] = sIdx
		tokenBoundary[idx] = boundary
	}
	if bgIdx < 0 {
		return nil, fmt.Errorf("missing background label")
	}

	return &LabelInfo{
		SpanClassNames:       spanNames,
		SpanLabelLookup:      spanLookup,
		TokenToSpanLabel:     tokenToSpan,
		TokenBoundaryTag:     tokenBoundary,
		BackgroundTokenLabel: bgIdx,
		BackgroundSpanLabel:  spanLookup[BackgroundLabel],
		NumTokenClasses:      len(ner),
		NERClassNames:        ner,
	}, nil
}
