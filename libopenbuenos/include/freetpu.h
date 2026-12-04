/*
 * libfreetpu - Public C11 / C++17 ABI header for FreeSilicon FreeTPU
 *
 * Canonical entry point for external consumers (e.g. llama.cpp ggml-freetpu).
 * Re-exports the Tensor G5 (Buenos A0) userspace runtime ABI from openbuenos.h.
 */
#ifndef FREETPU_H_
#define FREETPU_H_

#include "openbuenos.h"

#define FREETPU_API_VERSION_MAJOR OB_API_VERSION_MAJOR
#define FREETPU_API_VERSION_MINOR OB_API_VERSION_MINOR
#define FREETPU_API_VERSION_PATCH OB_API_VERSION_PATCH

#endif /* FREETPU_H_ */
