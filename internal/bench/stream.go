package bench

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"strings"
	"time"
)

type Stream struct {
	TTFTMs, TPOTMs                 float64
	PromptTokens, CompletionTokens int
	CachedTokens                   *int
}

func (s Stream) ValidCache() bool {
	return s.PromptTokens > 0 && s.CachedTokens != nil && *s.CachedTokens >= 0 && *s.CachedTokens <= s.PromptTokens
}

// ReadSSE returns a stable CSV failure reason, or an empty string for a
// complete text generation. Only a blank line dispatches an SSE event.
func (sample *Stream) ReadSSE(body io.Reader, reqStart time.Time) string {
	return sample.read(body, reqStart, false)
}

// ReadFirstText stops at the first text event for the W5 cancellation probe.
func ReadFirstText(body io.Reader) string {
	return new(Stream).read(body, time.Now(), true)
}

func (sample *Stream) read(body io.Reader, reqStart time.Time, firstOnly bool) string {
	const maxEventBytes = 1 << 20
	var (
		firstTokAt time.Time
		lastTokAt  time.Time
		tokenEvts  int
	)
	sc := bufio.NewScanner(body)
	sc.Buffer(make([]byte, 64*1024), maxEventBytes)
	var event bytes.Buffer
	done := false
	for sc.Scan() {
		line := sc.Text()
		if line != "" {
			if data, ok := strings.CutPrefix(line, "data:"); ok {
				if event.Len()+len(data) > maxEventBytes {
					return "read_error"
				}
				event.WriteString(strings.TrimPrefix(data, " "))
				event.WriteByte('\n')
			}
			continue
		}
		if event.Len() == 0 {
			continue
		}
		data := bytes.TrimSuffix(event.Bytes(), []byte("\n"))
		if bytes.Equal(data, []byte("[DONE]")) {
			done = true
			break
		}
		var chunk struct {
			Error   json.RawMessage `json:"error"`
			Choices []struct {
				Delta struct {
					Content string `json:"content"`
				} `json:"delta"`
			} `json:"choices"`
			Usage *struct {
				PromptTokens        int `json:"prompt_tokens"`
				CompletionTokens    int `json:"completion_tokens"`
				PromptTokensDetails *struct {
					CachedTokens *int `json:"cached_tokens"`
				} `json:"prompt_tokens_details"`
			} `json:"usage"`
		}
		if json.Unmarshal(data, &chunk) != nil {
			return "invalid_json"
		}
		event.Reset()
		if len(chunk.Error) > 0 && string(chunk.Error) != "null" {
			return "upstream_error"
		}

		if len(chunk.Choices) > 0 && chunk.Choices[0].Delta.Content != "" {
			if firstOnly {
				return ""
			}
			now := time.Now()
			if firstTokAt.IsZero() {
				firstTokAt = now
			}
			lastTokAt = now
			tokenEvts++
		}
		if chunk.Usage != nil {
			sample.PromptTokens = chunk.Usage.PromptTokens
			sample.CompletionTokens = chunk.Usage.CompletionTokens
			sample.CachedTokens = nil
			if chunk.Usage.PromptTokensDetails != nil {
				sample.CachedTokens = chunk.Usage.PromptTokensDetails.CachedTokens
			}
		}
	}
	switch {
	case errors.Is(sc.Err(), context.DeadlineExceeded):
		return "timeout"
	case sc.Err() != nil:
		return "read_error"
	case !done:
		return "missing_done"
	case tokenEvts == 0:
		return "no_content"
	}
	sample.TTFTMs = float64(firstTokAt.Sub(reqStart).Microseconds()) / 1000.0
	decodeSteps := sample.CompletionTokens - 1
	if decodeSteps <= 0 {
		decodeSteps = tokenEvts - 1
	}
	if decodeSteps > 0 && lastTokAt.After(firstTokAt) {
		sample.TPOTMs = (float64(lastTokAt.Sub(firstTokAt).Microseconds()) / 1000.0) / float64(decodeSteps)
	}

	if sample.CompletionTokens == 0 {
		sample.CompletionTokens = tokenEvts
	}
	return ""
}
