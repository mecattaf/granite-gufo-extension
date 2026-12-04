#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
typedef struct GraniteTokenizerHandle GraniteTokenizerHandle;
typedef struct {
  uint8_t* data;
  size_t len;
  size_t capacity;
} GraniteBytes;
typedef struct {
  int32_t* data;
  size_t len;
  size_t capacity;
} GraniteIds;
GraniteTokenizerHandle* granite_tokenizer_open(const uint8_t*, size_t,
                                               GraniteBytes*);
void granite_tokenizer_close(GraniteTokenizerHandle*);
void granite_bytes_free(GraniteBytes);
void granite_ids_free(GraniteIds);
int granite_tokenizer_encode(const GraniteTokenizerHandle*, const uint8_t*,
                             size_t, int, GraniteIds*, GraniteBytes*);
int granite_tokenizer_decode(const GraniteTokenizerHandle*, const int32_t*,
                             size_t, int, GraniteBytes*, GraniteBytes*);
uint32_t granite_tokenizer_vocab_size(const GraniteTokenizerHandle*);
int32_t granite_tokenizer_token_id(const GraniteTokenizerHandle*,
                                   const uint8_t*, size_t);
int granite_tokenizer_is_stop(const GraniteTokenizerHandle*, int32_t);
int granite_tokenizer_piece(const GraniteTokenizerHandle*, uint32_t,
                            GraniteBytes*, GraniteBytes*);
int granite_tokenizer_render(const GraniteTokenizerHandle*, const uint8_t*,
                             size_t, GraniteBytes*, GraniteBytes*);
#ifdef __cplusplus
}
#endif
