#ifndef DICERNN_FORMAT_H
#define DICERNN_FORMAT_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DICERNN_MAGIC        "DRNN0001"
#define DICERNN_FORMAT_VER   1u
#define DICERNN_ALIGN        64u

/* Recurrent cell families (100% pure RNN, 0 attention, 0 KV cache) */
enum DiceRnnCellKind {
    DICERNN_CELL_KDA             = 0,
    DICERNN_CELL_GENDELTA_VFIRST = 1,
    DICERNN_CELL_TITANS_MOMENTUM = 2,
    DICERNN_CELL_TTT_MLP         = 3,
    DICERNN_CELL_TITANS_TTT_MLP  = 4
};

/* Stability / gate cap regimes */
enum DiceRnnGateMode {
    DICERNN_GATE_LEGACY      = 0,
    DICERNN_GATE_LONG_STABLE = 1
};

/* Looped depth injection modes (Design A) */
enum DiceRnnLoopInject {
    DICERNN_LOOP_NONE     = 0,
    DICERNN_LOOP_GATED    = 1,
    DICERNN_LOOP_ADAPTER  = 2,
    DICERNN_LOOP_RESIDUAL = 3
};

/* Chat formatting templates */
enum DiceRnnChatFormat {
    DICERNN_CHAT_INSTRUCT = 0,
    DICERNN_CHAT_CHATML   = 1
};

/* Pre-tokenizer variants */
enum DiceRnnPretokKind {
    DICERNN_PRETOK_GPT2    = 0,
    DICERNN_PRETOK_QWEN25  = 1,
    DICERNN_PRETOK_SMOLLM2 = 2
};

/* Tensor storage dtypes */
enum DiceRnnDType {
    DICERNN_DTYPE_F32 = 0,
    DICERNN_DTYPE_F16 = 1,
    DICERNN_DTYPE_I8  = 2,
    DICERNN_DTYPE_I32 = 3
};

/* Header flags */
#define DICERNN_FLAG_TIE_WEIGHTS   (1u << 0)
#define DICERNN_FLAG_QKV_BIAS      (1u << 1)
#define DICERNN_FLAG_STABLE_GATES  (1u << 2)
#define DICERNN_FLAG_PER_CHANNEL   (1u << 3)
#define DICERNN_FLAG_QARC_CALIB    (1u << 4)
#define DICERNN_FLAG_MODEL_WSP     (1u << 5) /* Baked retention bases + auto Model-Level Live WSP */
#define DICERNN_FLAG_SIGMOID_GATE  (1u << 6) /* Pure-RNN v4 bounded sigmoid output gate: yn * sigmoid(g) */

#define DICERNN_WSP_SIDECAR_MAGIC  0x50535744u /* "DWSP" */

#pragma pack(push, 1)

typedef struct DiceRnnHeader {
    char     magic[8];             /* "DRNN0001" */
    uint32_t version;              /* 1 */
    uint32_t flags;                /* DICERNN_FLAG_* */

    uint32_t vocab_size;
    uint32_t d_model;
    uint32_t n_layers;
    uint32_t n_heads;
    uint32_t d_ff;
    uint32_t conv_kernel;

    uint32_t cell_kind;            /* enum DiceRnnCellKind */
    uint32_t gate_mode;            /* enum DiceRnnGateMode */
    uint32_t ttt_chunk_size;
    uint32_t ttt_mlp_mult;

    int32_t  eos_id;
    int32_t  im_start_id;
    int32_t  im_end_id;

    int32_t  calc_expert_layer;    /* -1 if disabled */
    int32_t  vm_expert_layer;      /* -1 if disabled */
    uint32_t calc_digits;
    uint32_t vm_max_cycles;

    uint32_t loop_iters;
    uint32_t loop_prelude_layers;
    uint32_t loop_coda_layers;
    uint32_t loop_inject_mode;
    uint32_t loop_max_iters;

    uint32_t moe_num_experts;
    uint32_t moe_top_k;
    uint32_t moe_shared_d_ff;
    uint32_t moe_routed_d_ff;

    uint32_t chat_format;          /* enum DiceRnnChatFormat */
    uint32_t pretok_kind;          /* enum DiceRnnPretokKind */
    float    rms_norm_eps;

    uint64_t total_params;
    uint32_t n_stop_ids;
    int32_t  stop_ids[8];

    uint64_t tok_offset;
    uint64_t tok_bytes;
    uint32_t n_tensors;
    uint32_t reserved0;
    uint64_t dir_offset;
    uint8_t  pad[48];              /* Pad header to exact 256 bytes */
} DiceRnnHeader;

typedef struct DiceRnnTensorEntry {
    char     name[72];             /* Null-terminated tensor key */
    uint32_t dtype;                /* enum DiceRnnDType */
    uint32_t ndim;
    uint32_t shape[4];
    uint64_t data_offset;          /* 64-byte aligned offset from file start */
    uint64_t data_bytes;
    uint8_t  pad[16];              /* Exact 128 bytes per entry */
} DiceRnnTensorEntry;

/* Embedded Tokenizer Blob Header at header.tok_offset */
typedef struct DiceRnnTokHeader {
    uint32_t magic;                /* 0x4B4F5444 = "DTOK" */
    uint32_t pretok_kind;
    uint32_t n_vocab;
    uint32_t n_merges;
    uint32_t n_special;
    uint32_t reserved;
} DiceRnnTokHeader;

#pragma pack(pop)

#ifdef __cplusplus
static_assert(sizeof(DiceRnnHeader) == 256, "DiceRnnHeader must be 256 bytes");
static_assert(sizeof(DiceRnnTensorEntry) == 128, "DiceRnnTensorEntry must be 128 bytes");
#endif

#ifdef __cplusplus
}
#endif

#endif /* DICERNN_FORMAT_H */
