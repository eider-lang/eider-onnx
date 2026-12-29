/* The C half of eider-onnx. Eider can pass C numbers and byte lists only, so models and answers are kept here and named
 * by a number, and tensors go across as bytes, laid out as onnx.ei describes. Whatever number or bytes come in, nothing
 * here reads outside them: a wrong one is an error.
 *
 * Every function that can fail returns -1 and writes why into `err`, as text that ends with a zero. */
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "onnxruntime/onnxruntime_c_api.h"

/* The oldest ONNX Runtime that will do is 1.16. Everything used here is older, and later ones keep it. */
#define API_VERSION 16
#define MOST_DIMS 32

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;

/* ---- the runtime, loaded once and kept */

static const OrtApi *ort;
static OrtEnv *env;
static OrtMemoryInfo *memory;
static OrtAllocator *allocator;
static char *loaded_from;

static int64_t fail(uint8_t *err, uint64_t err_len, const char *why) {
    if (err_len > 0) snprintf((char *)err, err_len, "%s", why);
    return -1;
}

/* Whether `status` is an error, which is then written and released. */
static int bad(OrtStatus *status, uint8_t *err, uint64_t err_len) {
    if (!status) return 0;
    fail(err, err_len, ort->GetErrorMessage(status));
    ort->ReleaseStatus(status);
    return 1;
}

static char *text_of(const uint8_t *p, uint64_t n) {
    if (memchr(p, 0, n)) return NULL;
    char *s = malloc(n + 1);
    if (!s) return NULL;
    memcpy(s, p, n);
    s[n] = 0;
    return s;
}

static int64_t load(const char *path, uint8_t *err, uint64_t err_len) {
    if (ort) return strcmp(path, loaded_from) == 0 ? 0 : fail(err, err_len, "another ONNX Runtime is loaded already");
    /* The official builds send usage data to Microsoft unless this is set before they start (their docs/Privacy.md).
     * Whoever wants that can set it to 0. */
    setenv("ORT_DISABLE_TELEMETRY", "1", 0);
    const char *allowed = getenv("ORT_DISABLE_TELEMETRY");
    void *library = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!library) return fail(err, err_len, dlerror());
    const OrtApiBase *(*base)(void);
    *(void **)&base = dlsym(library, "OrtGetApiBase");
    if (!base) {
        dlclose(library);
        return fail(err, err_len, "not an ONNX Runtime library");
    }
    const OrtApi *api = base()->GetApi(API_VERSION);
    if (!api) {
        char why[128];
        snprintf(why, sizeof why, "ONNX Runtime %s is too old: 1.%d or later is needed", base()->GetVersionString(), API_VERSION);
        dlclose(library);
        return fail(err, err_len, why);
    }
    ort = api;
    char *kept = strdup(path);
    if (!kept) fail(err, err_len, "out of memory");
    if (!kept || bad(api->CreateEnv(ORT_LOGGING_LEVEL_FATAL, "eider", &env), err, err_len) ||
        bad(allowed && allowed[0] == '0' ? NULL : api->DisableTelemetryEvents(env), err, err_len) ||
        bad(api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &memory), err, err_len) ||
        bad(api->GetAllocatorWithDefaultOptions(&allocator), err, err_len)) {
        /* The library stays: ONNX Runtime does not support being unloaded and loaded again. */
        if (memory) api->ReleaseMemoryInfo(memory);
        if (env) api->ReleaseEnv(env);
        memory = NULL;
        env = NULL;
        ort = NULL;
        free(kept);
        return -1;
    }
    loaded_from = kept;
    return 0;
}

int64_t eider_onnx_load(const uint8_t *path, uint64_t path_len, uint8_t *err, uint64_t err_len) {
    char *p = text_of(path, path_len);
    if (!p) return fail(err, err_len, "not a path");
    pthread_mutex_lock(&lock);
    int64_t r = load(p, err, err_len);
    pthread_mutex_unlock(&lock);
    free(p);
    return r;
}

/* ---- what the numbers name: a model or an answer. A number is used once, so an old one never names something new. */

struct bytes {
    uint8_t *at;
    uint64_t len, room;
    int failed;
};

struct entry {
    int64_t number;
    OrtSession *session; /* a model, or NULL and then `answer` */
    struct bytes answer;
    int users; /* runs in progress, and one while it is open */
    struct entry *next;
};

#define BUCKETS 256
static struct entry *entries[BUCKETS];
static int64_t last_number;

static int64_t keep(OrtSession *session, struct bytes answer) {
    struct entry *e = calloc(1, sizeof *e);
    if (!e) return -1;
    e->session = session;
    e->answer = answer;
    e->users = 1;
    pthread_mutex_lock(&lock);
    e->number = ++last_number;
    e->next = entries[e->number % BUCKETS];
    entries[e->number % BUCKETS] = e;
    pthread_mutex_unlock(&lock);
    return e->number;
}

/* With the lock held. */
static struct entry **find(int64_t number) {
    struct entry **e = &entries[(uint64_t)number % BUCKETS];
    while (*e && (*e)->number != number) e = &(*e)->next;
    return e;
}

static void release(struct entry *e) {
    pthread_mutex_lock(&lock);
    int gone = --e->users == 0;
    pthread_mutex_unlock(&lock);
    if (!gone) return;
    if (e->session) ort->ReleaseSession(e->session);
    free(e->answer.at);
    free(e);
}

static struct entry *use_model(int64_t number) {
    pthread_mutex_lock(&lock);
    struct entry *e = *find(number);
    if (e && !e->session) e = NULL;
    if (e) e->users++;
    pthread_mutex_unlock(&lock);
    return e;
}

/* Take a number out of use. What it names goes when the last run on it has ended. */
void eider_onnx_close(int64_t number) {
    pthread_mutex_lock(&lock);
    struct entry **at = find(number), *e = *at;
    if (e) *at = e->next;
    pthread_mutex_unlock(&lock);
    if (e) release(e);
}

/* ---- bytes in and out */

static void put(struct bytes *b, const void *p, uint64_t n) {
    uint64_t padded = (n + 7) / 8 * 8;
    if (b->failed) return;
    if (b->room - b->len < padded) {
        uint64_t room = (b->len + padded) * 2;
        uint8_t *at = realloc(b->at, room);
        if (!at) {
            b->failed = 1;
            return;
        }
        b->at = at;
        b->room = room;
    }
    if (n) memcpy(b->at + b->len, p, n);
    memset(b->at + b->len + n, 0, padded - n);
    b->len += padded;
}

static void put_number(struct bytes *b, int64_t n) { put(b, &n, 8); }

struct reader {
    const uint8_t *at;
    uint64_t left;
    int failed;
};

static const uint8_t *get(struct reader *r, uint64_t n) {
    if (r->failed || n > r->left || (n + 7) / 8 * 8 > r->left) {
        r->failed = 1;
        return NULL;
    }
    const uint8_t *p = r->at;
    r->at += (n + 7) / 8 * 8;
    r->left -= (n + 7) / 8 * 8;
    return p;
}

static int64_t get_number(struct reader *r) {
    int64_t n = 0;
    const uint8_t *p = get(r, 8);
    if (p) memcpy(&n, p, 8);
    return n;
}

/* A name, with the zero that ends it. */
static const char *get_name(struct reader *r) {
    int64_t n = get_number(r);
    const uint8_t *p = n > 0 ? get(r, (uint64_t)n) : NULL;
    if (!p || p[n - 1] != 0) {
        r->failed = 1;
        return NULL;
    }
    return (const char *)p;
}

static uint64_t size_of(int64_t type) {
    switch (type) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL: return 1;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16: return 2;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32: return 4;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64: return 8;
    default: return 0;
    }
}

static int64_t answer(struct bytes b, uint8_t *err, uint64_t err_len) {
    int64_t number = b.failed ? -1 : keep(NULL, b);
    if (number > 0) return number;
    free(b.at);
    return fail(err, err_len, "out of memory");
}

/* ---- models */

int64_t eider_onnx_open(const uint8_t *path, uint64_t path_len, int32_t threads, uint8_t *err, uint64_t err_len) {
    pthread_mutex_lock(&lock);
    int ready = ort != NULL;
    pthread_mutex_unlock(&lock);
    if (!ready) return fail(err, err_len, "ONNX Runtime is not loaded");
    char *p = text_of(path, path_len);
    if (!p) return fail(err, err_len, "not a path");
    OrtSessionOptions *options = NULL;
    OrtSession *session = NULL;
    int failed = bad(ort->CreateSessionOptions(&options), err, err_len) || bad(ort->SetIntraOpNumThreads(options, threads), err, err_len) ||
                 bad(ort->CreateSession(env, p, options, &session), err, err_len);
    if (options) ort->ReleaseSessionOptions(options);
    free(p);
    if (failed) return -1;
    int64_t number = keep(session, (struct bytes){0});
    if (number > 0) return number;
    ort->ReleaseSession(session);
    return fail(err, err_len, "out of memory");
}

static int put_shape(struct bytes *b, const OrtTensorTypeAndShapeInfo *info, uint8_t *err, uint64_t err_len) {
    enum ONNXTensorElementDataType type;
    size_t dims;
    int64_t shape[MOST_DIMS];
    if (bad(ort->GetTensorElementType(info, &type), err, err_len) || bad(ort->GetDimensionsCount(info, &dims), err, err_len)) return -1;
    if (dims > MOST_DIMS) return (int)fail(err, err_len, "a tensor has too many dimensions");
    if (bad(ort->GetDimensions(info, shape, dims), err, err_len)) return -1;
    put_number(b, type);
    put_number(b, (int64_t)dims);
    put(b, shape, dims * 8);
    return 0;
}

/* One input or output: its name, type and shape. One that is no tensor has type 0. */
static int describe(struct bytes *b, OrtSession *s, size_t i, int output, uint8_t *err, uint64_t err_len) {
    char *name = NULL;
    OrtTypeInfo *type = NULL;
    const OrtTensorTypeAndShapeInfo *info = NULL;
    int failed = bad(output ? ort->SessionGetOutputName(s, i, allocator, &name) : ort->SessionGetInputName(s, i, allocator, &name), err, err_len);
    if (!failed) {
        put_number(b, (int64_t)strlen(name));
        put(b, name, strlen(name));
        failed = bad(output ? ort->SessionGetOutputTypeInfo(s, i, &type) : ort->SessionGetInputTypeInfo(s, i, &type), err, err_len) ||
                 bad(ort->CastTypeInfoToTensorInfo(type, &info), err, err_len);
    }
    if (!failed && info) failed = put_shape(b, info, err, err_len) != 0;
    if (!failed && !info) {
        put_number(b, 0);
        put_number(b, 0);
    }
    if (type) ort->ReleaseTypeInfo(type);
    if (name) {
        OrtStatus *ignored = ort->AllocatorFree(allocator, name);
        if (ignored) ort->ReleaseStatus(ignored);
    }
    return failed ? -1 : 0;
}

/* What a model takes and gives: the inputs' count and each of them, then the same for the outputs. */
int64_t eider_onnx_describe(int64_t model, uint8_t *err, uint64_t err_len) {
    struct entry *e = use_model(model);
    if (!e) return fail(err, err_len, "the model is closed");
    struct bytes b = {0};
    int failed = 0;
    for (int output = 0; output < 2 && !failed; output++) {
        size_t n = 0;
        failed = bad(output ? ort->SessionGetOutputCount(e->session, &n) : ort->SessionGetInputCount(e->session, &n), err, err_len);
        put_number(&b, (int64_t)n);
        for (size_t i = 0; i < n && !failed; i++) failed = describe(&b, e->session, i, output, err, err_len) != 0;
    }
    release(e);
    if (failed) {
        free(b.at);
        return -1;
    }
    return answer(b, err, err_len);
}

static int get_tensor(struct reader *r, OrtValue **value, uint8_t *err, uint64_t err_len) {
    int64_t type = get_number(r), dims = get_number(r);
    int64_t shape[MOST_DIMS];
    if (r->failed || dims < 0 || dims > MOST_DIMS) return (int)fail(err, err_len, "an input has too many dimensions");
    const uint8_t *p = get(r, (uint64_t)dims * 8);
    if (p) memcpy(shape, p, (size_t)dims * 8);
    int64_t len = get_number(r);
    const uint8_t *data = len >= 0 ? get(r, (uint64_t)len) : NULL;
    if (r->failed || !data) return (int)fail(err, err_len, "the inputs are cut short");
    uint64_t want = size_of(type);
    if (!want) return (int)fail(err, err_len, "an input has a type that is not supported");
    for (int64_t i = 0; i < dims; i++) {
        if (shape[i] < 0 || __builtin_mul_overflow(want, (uint64_t)shape[i], &want)) return (int)fail(err, err_len, "an input has a wrong shape");
    }
    if (want != (uint64_t)len) return (int)fail(err, err_len, "an input's data does not fill its shape");
    /* The model only reads its inputs, so they are used where they are. */
    return bad(ort->CreateTensorWithDataAsOrtValue(memory, (void *)data, (size_t)len, shape, (size_t)dims, (enum ONNXTensorElementDataType)type, value), err, err_len) ? -1 : 0;
}

static int put_tensor(struct bytes *b, OrtValue *value, uint8_t *err, uint64_t err_len) {
    int tensor = 0;
    if (bad(ort->IsTensor(value, &tensor), err, err_len)) return -1;
    if (!tensor) return (int)fail(err, err_len, "an output is not a tensor");
    OrtTensorTypeAndShapeInfo *info = NULL;
    enum ONNXTensorElementDataType type = 0;
    size_t n = 0;
    void *data = NULL;
    int failed = bad(ort->GetTensorTypeAndShape(value, &info), err, err_len) || bad(ort->GetTensorElementType(info, &type), err, err_len) ||
                 bad(ort->GetTensorShapeElementCount(info, &n), err, err_len);
    if (!failed && !size_of(type)) failed = fail(err, err_len, "an output has a type that is not supported") != 0;
    if (!failed) failed = bad(ort->GetTensorMutableData(value, &data), err, err_len) || put_shape(b, info, err, err_len) != 0;
    if (!failed) {
        put_number(b, (int64_t)(n * size_of(type)));
        put(b, data, n * size_of(type));
    }
    if (info) ort->ReleaseTensorTypeAndShapeInfo(info);
    return failed ? -1 : 0;
}

/* Run a model. The request is the inputs' count, each one's name and tensor, the outputs' count and their names. */
int64_t eider_onnx_run(int64_t model, const uint8_t *request, uint64_t request_len, uint8_t *err, uint64_t err_len) {
    struct entry *e = use_model(model);
    if (!e) return fail(err, err_len, "the model is closed");
    struct reader r = {request, request_len, 0};
    struct bytes b = {0};
    int failed = 1;
    const char **names = NULL;
    OrtValue **values = NULL;
    /* An input takes 40 bytes or more and an output's name 16, so the counts are bounded by the length. */
    int64_t in = get_number(&r), out = 0;
    if (r.failed || in < 0 || (uint64_t)in > request_len / 40) {
        fail(err, err_len, "the inputs are cut short");
        goto done;
    }
    uint64_t room = (uint64_t)in + request_len / 16 + 1;
    names = calloc(room, sizeof *names);
    values = calloc(room, sizeof *values);
    if (!names || !values) {
        fail(err, err_len, "out of memory");
        goto done;
    }
    for (int64_t i = 0; i < in; i++) {
        names[i] = get_name(&r);
        if (get_tensor(&r, &values[i], err, err_len) != 0) goto done;
    }
    out = get_number(&r);
    if (r.failed || out < 0 || (uint64_t)out > request_len / 16) {
        out = 0;
        fail(err, err_len, "the inputs are cut short");
        goto done;
    }
    for (int64_t i = 0; i < out; i++) names[in + i] = get_name(&r);
    if (r.failed) {
        fail(err, err_len, "a name is empty or cut short");
        goto done;
    }
    if (bad(ort->Run(e->session, NULL, names, (const OrtValue *const *)values, (size_t)in, names + in, (size_t)out, values + in), err, err_len)) goto done;
    failed = 0;
    put_number(&b, out);
    for (int64_t i = 0; i < out && !failed; i++) failed = put_tensor(&b, values[in + i], err, err_len) != 0;
done:
    for (int64_t i = 0; values && i < in + out; i++) {
        if (values[i]) ort->ReleaseValue(values[i]);
    }
    free(values);
    free(names);
    release(e);
    if (failed) {
        free(b.at);
        return -1;
    }
    return answer(b, err, err_len);
}

/* An answer's length, or -1 if the number names none. */
int64_t eider_onnx_size(int64_t number) {
    pthread_mutex_lock(&lock);
    struct entry *e = *find(number);
    int64_t n = e && !e->session ? (int64_t)e->answer.len : -1;
    pthread_mutex_unlock(&lock);
    return n;
}

/* Copy an answer into `out`, as much as fits, and take its number out of use. */
void eider_onnx_take(int64_t number, uint8_t *out, uint64_t out_len) {
    pthread_mutex_lock(&lock);
    struct entry **at = find(number), *e = *at;
    if (e && e->session) e = NULL;
    if (e) *at = e->next;
    pthread_mutex_unlock(&lock);
    if (!e) return;
    memcpy(out, e->answer.at, e->answer.len < out_len ? e->answer.len : out_len);
    release(e);
}
