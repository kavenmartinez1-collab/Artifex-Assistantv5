/* Minimal nvml.h stub (2026-12-04) — this CUDA 12.8 install ships no nvml.h.
   ggml-cuda.cu only needs declarations + enum values for runtime-resolved
   (GetProcAddress) NVML brand detection; the real nvml.dll (driver) provides
   the implementations. Enum values match NVIDIA's documented nvml.h ABI. */
#ifndef __NVML_STUB_H__
#define __NVML_STUB_H__

#ifdef __cplusplus
extern "C" {
#endif

typedef struct nvmlDevice_st* nvmlDevice_t;

typedef enum nvmlReturn_enum {
    NVML_SUCCESS = 0
} nvmlReturn_t;

typedef enum nvmlBrandType_enum {
    NVML_BRAND_UNKNOWN            = 0,
    NVML_BRAND_QUADRO             = 1,
    NVML_BRAND_TESLA             = 2,
    NVML_BRAND_NVS               = 3,
    NVML_BRAND_GRID              = 4,
    NVML_BRAND_GEFORCE           = 5,
    NVML_BRAND_TITAN             = 6,
    NVML_BRAND_NVIDIA_VAPPS      = 7,
    NVML_BRAND_NVIDIA_VPC        = 8,
    NVML_BRAND_NVIDIA_VCS        = 9,
    NVML_BRAND_NVIDIA_VWS        = 10,
    NVML_BRAND_NVIDIA_CLOUD_GAMING = 11,
    NVML_BRAND_QUADRO_RTX        = 12,
    NVML_BRAND_NVIDIA_RTX        = 13,
    NVML_BRAND_NVIDIA            = 14,
    NVML_BRAND_GEFORCE_RTX       = 15,
    NVML_BRAND_TITAN_RTX         = 16,
    NVML_BRAND_COUNT
} nvmlBrandType_t;

nvmlReturn_t nvmlInit_v2(void);
nvmlReturn_t nvmlShutdown(void);
nvmlReturn_t nvmlDeviceGetHandleByPciBusId_v2(const char* pciBusId, nvmlDevice_t* device);
nvmlReturn_t nvmlDeviceGetBrand(nvmlDevice_t device, nvmlBrandType_t* type);

#ifdef __cplusplus
}
#endif

#endif /* __NVML_STUB_H__ */
