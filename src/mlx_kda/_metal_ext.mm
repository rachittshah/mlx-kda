// mlx-kda native Metal helper.
//
// Built at runtime by mlx_kda/native.py with:
//   clang++ -std=c++17 -O2 -ObjC++ -fobjc-arc -dynamiclib
//           -framework Metal -framework Foundation -framework IOKit
//
// C ABI only. Every JSON entry point returns a malloc'd UTF-8 string that the
// caller must release with mlxkda_free(). No entry point may throw or abort:
// Objective-C exceptions are caught and reported as {"ok": false, "error": ...}.

#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <Metal/Metal.h>
#include <mach/mach_time.h>
#include <stdlib.h>
#include <string.h>

#include <vector>

extern "C" {
int mlxkda_abi_version(void);
void mlxkda_free(char* p);
char* mlxkda_query_gpu_info(void);
char* mlxkda_introspect_pipeline(const char* msl_source, const char* fn_name);
char* mlxkda_measure_overhead(int iters);
}

// ---------------------------------------------------------------------------
// JSON helpers
// ---------------------------------------------------------------------------

static NSString* hex_of_data(NSData* data, NSUInteger max_bytes) {
  const unsigned char* bytes = (const unsigned char*)data.bytes;
  NSUInteger n = MIN(data.length, max_bytes);
  NSMutableString* s = [NSMutableString stringWithCapacity:n * 2 + 8];
  for (NSUInteger i = 0; i < n; ++i) [s appendFormat:@"%02x", bytes[i]];
  if (data.length > max_bytes) [s appendString:@"..."];
  return s;
}

// NSData holding a NUL-terminated C string (IOKit often stores names this way).
static NSString* string_of_cstring_data(NSData* data) {
  if (data.length == 0) return nil;
  const char* bytes = (const char*)data.bytes;
  NSUInteger len = strnlen(bytes, data.length);
  if (len == 0) return nil;
  for (NSUInteger i = 0; i < len; ++i) {
    unsigned char c = (unsigned char)bytes[i];
    if (c < 0x20 || c > 0x7e) return nil;
  }
  return [[NSString alloc] initWithBytes:bytes length:len encoding:NSUTF8StringEncoding];
}

// Convert arbitrary Foundation / CF-bridged values into JSON-serializable ones.
static id json_safe(id value, int depth) {
  if (value == nil || value == [NSNull null]) return [NSNull null];
  if (depth > 8) return [value description] ?: [NSNull null];
  if ([value isKindOfClass:[NSString class]]) return value;
  if ([value isKindOfClass:[NSNumber class]]) {
    NSNumber* num = (NSNumber*)value;
    const char* t = num.objCType;
    if (t && (strcmp(t, "d") == 0 || strcmp(t, "f") == 0)) {
      double d = num.doubleValue;
      if (isnan(d) || isinf(d)) return [NSNull null];
    }
    return num;
  }
  if ([value isKindOfClass:[NSData class]]) {
    NSString* s = string_of_cstring_data((NSData*)value);
    return s ?: hex_of_data((NSData*)value, 256);
  }
  if ([value isKindOfClass:[NSArray class]]) {
    NSMutableArray* out = [NSMutableArray array];
    for (id v in (NSArray*)value) [out addObject:json_safe(v, depth + 1)];
    return out;
  }
  if ([value isKindOfClass:[NSDictionary class]]) {
    NSMutableDictionary* out = [NSMutableDictionary dictionary];
    for (id k in (NSDictionary*)value) {
      NSString* key = [k isKindOfClass:[NSString class]] ? k : [k description];
      out[key] = json_safe(((NSDictionary*)value)[k], depth + 1);
    }
    return out;
  }
  if ([value isKindOfClass:[NSDate class]]) return [value description];
  return [value description] ?: [NSNull null];
}

static char* dup_utf8(NSString* s) {
  const char* utf8 = s.UTF8String;
  if (!utf8) utf8 = "{\"ok\": false, \"error\": \"utf8 conversion failed\"}";
  size_t n = strlen(utf8);
  char* out = (char*)malloc(n + 1);
  if (!out) return NULL;
  memcpy(out, utf8, n + 1);
  return out;
}

static char* to_json(NSDictionary* dict) {
  NSError* err = nil;
  id safe = json_safe(dict, 0);
  NSData* data = [NSJSONSerialization dataWithJSONObject:safe options:0 error:&err];
  if (!data) {
    NSString* msg = err.localizedDescription ?: @"unknown";
    NSDictionary* fallback = @{@"ok" : @NO, @"error" : [@"json serialization failed: " stringByAppendingString:msg]};
    data = [NSJSONSerialization dataWithJSONObject:fallback options:0 error:nil];
    if (!data) return dup_utf8(@"{\"ok\": false, \"error\": \"json serialization failed\"}");
  }
  NSString* s = [[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding];
  return dup_utf8(s);
}

static char* exception_json(NSException* e) {
  NSString* msg = [NSString stringWithFormat:@"objc exception %@: %@", e.name, e.reason];
  return to_json(@{@"ok" : @NO, @"available" : @NO, @"error" : msg});
}

static id or_null(id v) { return v ?: [NSNull null]; }

static double ticks_to_ns(uint64_t ticks) {
  static mach_timebase_info_data_t tb = {0, 0};
  if (tb.denom == 0) mach_timebase_info(&tb);
  return (double)ticks * (double)tb.numer / (double)tb.denom;
}

// ---------------------------------------------------------------------------
// ABI
// ---------------------------------------------------------------------------

int mlxkda_abi_version(void) { return 1; }

void mlxkda_free(char* p) { free(p); }

// ---------------------------------------------------------------------------
// GPU info
// ---------------------------------------------------------------------------

static NSDictionary* registry_props(io_registry_entry_t entry) {
  CFMutableDictionaryRef props = NULL;
  if (IORegistryEntryCreateCFProperties(entry, &props, kCFAllocatorDefault, 0) != KERN_SUCCESS || !props) {
    return nil;
  }
  return (NSDictionary*)CFBridgingRelease(props);
}

static NSString* as_string(id v) {
  if ([v isKindOfClass:[NSString class]]) return v;
  if ([v isKindOfClass:[NSData class]]) return string_of_cstring_data(v);
  return nil;
}

static NSNumber* as_number(id v) {
  if ([v isKindOfClass:[NSNumber class]]) return v;
  if ([v isKindOfClass:[NSData class]]) {
    NSData* d = v;
    if (d.length == 4) {
      uint32_t x;
      memcpy(&x, d.bytes, 4);
      return @(x);
    }
    if (d.length == 8) {
      uint64_t x;
      memcpy(&x, d.bytes, 8);
      return @(x);
    }
  }
  return nil;
}

// Fill model / core count / plugin / perf stats from the IOAccelerator matching
// the Metal device (by registry ID), falling back to the first accelerator.
static void fill_iokit(NSMutableDictionary* out, uint64_t want_registry_id) {
  io_iterator_t iter = IO_OBJECT_NULL;
  if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("IOAccelerator"), &iter) != KERN_SUCCESS) {
    out[@"iokit_error"] = @"IOServiceGetMatchingServices failed";
    return;
  }
  NSDictionary* chosen = nil;
  NSDictionary* chosen_parent = nil;
  io_registry_entry_t entry;
  while ((entry = IOIteratorNext(iter)) != IO_OBJECT_NULL) {
    NSDictionary* props = registry_props(entry);
    NSDictionary* parent_props = nil;
    io_registry_entry_t parent = IO_OBJECT_NULL;
    if (IORegistryEntryGetParentEntry(entry, kIOServicePlane, &parent) == KERN_SUCCESS) {
      parent_props = registry_props(parent);
      IOObjectRelease(parent);
    }
    uint64_t entry_id = 0;
    IORegistryEntryGetRegistryEntryID(entry, &entry_id);
    IOObjectRelease(entry);
    BOOL matches = (want_registry_id != 0 && entry_id == want_registry_id);
    if (chosen == nil || matches) {
      chosen = props;
      chosen_parent = parent_props;
    }
    if (matches) break;
  }
  IOObjectRelease(iter);
  if (!chosen) {
    out[@"iokit_error"] = @"no IOAccelerator found";
    return;
  }
  NSString* model = as_string(chosen[@"model"]) ?: as_string(chosen_parent[@"model"]);
  NSNumber* cores = as_number(chosen[@"gpu-core-count"]) ?: as_number(chosen_parent[@"gpu-core-count"]);
  NSString* plugin = as_string(chosen[@"MetalPluginName"]) ?: as_string(chosen_parent[@"MetalPluginName"]);
  id perf = chosen[@"PerformanceStatistics"] ?: chosen_parent[@"PerformanceStatistics"];
  out[@"model"] = or_null(model);
  out[@"gpu_core_count"] = or_null(cores);
  out[@"metal_plugin_name"] = or_null(plugin);
  out[@"performance_statistics"] = [perf isKindOfClass:[NSDictionary class]] ? json_safe(perf, 0) : [NSNull null];
}

char* mlxkda_query_gpu_info(void) {
  @autoreleasepool {
    @try {
      NSMutableDictionary* out = [NSMutableDictionary dictionary];
      id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
      if (!dev) {
        out[@"ok"] = @NO;
        out[@"available"] = @NO;
        out[@"error"] = @"MTLCreateSystemDefaultDevice returned nil";
        fill_iokit(out, 0);
        return to_json(out);
      }
      out[@"ok"] = @YES;
      out[@"available"] = @YES;
      out[@"backend"] = @"metal";
      out[@"name"] = or_null(dev.name);
      if (@available(macOS 14.0, *)) {
        out[@"architecture"] = or_null(dev.architecture.name);
      } else {
        out[@"architecture"] = [NSNull null];
      }
      out[@"has_unified_memory"] = @(dev.hasUnifiedMemory);
      out[@"max_threadgroup_memory_length"] = @(dev.maxThreadgroupMemoryLength);
      MTLSize mt = dev.maxThreadsPerThreadgroup;
      out[@"max_threads_per_threadgroup"] = @[ @(mt.width), @(mt.height), @(mt.depth) ];
      out[@"recommended_max_working_set_size"] = @(dev.recommendedMaxWorkingSetSize);
      out[@"max_buffer_length"] = @(dev.maxBufferLength);
      out[@"registry_id"] = @(dev.registryID);

      NSMutableArray* sets = [NSMutableArray array];
      BOOL has_ts = NO;
      for (id<MTLCounterSet> cs in dev.counterSets) {
        if (cs.name) [sets addObject:cs.name];
        if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) has_ts = YES;
      }
      out[@"counter_sets"] = sets;
      out[@"supports_gpu_timestamp_counter"] = @(has_ts);
      out[@"supports_counter_sampling"] = @{
        @"stage" : @([dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]),
        @"dispatch" : @([dev supportsCounterSampling:MTLCounterSamplingPointAtDispatchBoundary]),
        @"draw" : @([dev supportsCounterSampling:MTLCounterSamplingPointAtDrawBoundary]),
        @"blit" : @([dev supportsCounterSampling:MTLCounterSamplingPointAtBlitBoundary]),
        @"tile" : @([dev supportsCounterSampling:MTLCounterSamplingPointAtTileDispatchBoundary]),
      };
      out[@"supports_family"] = @{
        @"apple7" : @([dev supportsFamily:MTLGPUFamilyApple7]),
        @"apple8" : @([dev supportsFamily:MTLGPUFamilyApple8]),
        @"apple9" : @([dev supportsFamily:MTLGPUFamilyApple9]),
        @"metal3" : @([dev supportsFamily:MTLGPUFamilyMetal3]),
      };
      fill_iokit(out, dev.registryID);
      return to_json(out);
    } @catch (NSException* e) {
      return exception_json(e);
    }
  }
}

// ---------------------------------------------------------------------------
// Pipeline introspection
// ---------------------------------------------------------------------------

static MTLCompileOptions* make_compile_options(void) {
  MTLCompileOptions* opts = [MTLCompileOptions new];
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
  if (@available(macOS 15.0, *)) {
    opts.mathMode = MTLMathModeFast;
  }
#endif
  return opts;
}

char* mlxkda_introspect_pipeline(const char* msl_source, const char* fn_name) {
  @autoreleasepool {
    @try {
      NSMutableDictionary* out = [NSMutableDictionary dictionary];
      out[@"ok"] = @NO;
      out[@"compile_ms"] = [NSNull null];
      out[@"compiler_messages"] = @"";
      out[@"error"] = [NSNull null];
      out[@"max_total_threads_per_threadgroup"] = [NSNull null];
      out[@"thread_execution_width"] = [NSNull null];
      out[@"static_threadgroup_memory_length"] = [NSNull null];
      if (!msl_source || !fn_name) {
        out[@"error"] = @"msl_source and fn_name are required";
        return to_json(out);
      }
      id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
      if (!dev) {
        out[@"error"] = @"no Metal device";
        return to_json(out);
      }
      NSString* src = [NSString stringWithUTF8String:msl_source];
      NSString* name = [NSString stringWithUTF8String:fn_name];
      if (!src || !name) {
        out[@"error"] = @"source or function name is not valid UTF-8";
        return to_json(out);
      }
      NSError* err = nil;
      uint64_t t0 = mach_absolute_time();
      id<MTLLibrary> lib = [dev newLibraryWithSource:src options:make_compile_options() error:&err];
      uint64_t t1 = mach_absolute_time();
      out[@"compile_ms"] = @(ticks_to_ns(t1 - t0) / 1e6);
      // The compiler reports warnings through err even when lib is non-nil.
      if (err) out[@"compiler_messages"] = err.localizedDescription ?: @"";
      if (!lib) {
        out[@"error"] = @"newLibraryWithSource failed";
        return to_json(out);
      }
      id<MTLFunction> fn = [lib newFunctionWithName:name];
      if (!fn) {
        out[@"error"] = [NSString stringWithFormat:@"function '%@' not found; library has: %@", name,
                                                   [lib.functionNames componentsJoinedByString:@", "]];
        return to_json(out);
      }
      NSError* perr = nil;
      uint64_t t2 = mach_absolute_time();
      id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&perr];
      uint64_t t3 = mach_absolute_time();
      out[@"pipeline_ms"] = @(ticks_to_ns(t3 - t2) / 1e6);
      if (!pso) {
        out[@"error"] = [@"newComputePipelineStateWithFunction failed: "
            stringByAppendingString:(perr.localizedDescription ?: @"unknown")];
        return to_json(out);
      }
      out[@"ok"] = @YES;
      out[@"max_total_threads_per_threadgroup"] = @(pso.maxTotalThreadsPerThreadgroup);
      out[@"thread_execution_width"] = @(pso.threadExecutionWidth);
      out[@"static_threadgroup_memory_length"] = @(pso.staticThreadgroupMemoryLength);
      return to_json(out);
    } @catch (NSException* e) {
      return exception_json(e);
    }
  }
}

// ---------------------------------------------------------------------------
// Command overhead
// ---------------------------------------------------------------------------

static NSString* const kNoopSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void mlxkda_noop(device uint* out [[buffer(0)]],\n"
     "                        uint tid [[thread_position_in_grid]]) {\n"
     "  if (tid == 0) out[0] = 1u;\n"
     "}\n";

// Runs the stage-boundary timestamp path. Returns nil on success, else an error string.
static NSString* measure_counter_path(id<MTLDevice> dev, id<MTLCommandQueue> queue, id<MTLComputePipelineState> pso,
                                      id<MTLBuffer> buf, int iters, NSMutableDictionary* out) {
  id<MTLCounterSet> ts_set = nil;
  for (id<MTLCounterSet> cs in dev.counterSets) {
    if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) ts_set = cs;
  }
  if (!ts_set) return @"timestamp counter set not available";
  if (![dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
    return @"stage-boundary counter sampling not supported";
  }
  out[@"gpu_timestamp_supported"] = @YES;
  MTLCounterSampleBufferDescriptor* desc = [MTLCounterSampleBufferDescriptor new];
  desc.counterSet = ts_set;
  desc.sampleCount = 2;
  desc.storageMode = MTLStorageModeShared;
  desc.label = @"mlxkda-ts";
  NSError* err = nil;
  id<MTLCounterSampleBuffer> sbuf = [dev newCounterSampleBufferWithDescriptor:desc error:&err];
  if (!sbuf) {
    return [@"newCounterSampleBufferWithDescriptor failed: " stringByAppendingString:(err.localizedDescription ?: @"")];
  }

  MTLTimestamp cpu0 = 0, gpu0 = 0, cpu1 = 0, gpu1 = 0;
  uint64_t mach0a = mach_absolute_time();
  [dev sampleTimestamps:&cpu0 gpuTimestamp:&gpu0];
  uint64_t mach0b = mach_absolute_time();

  std::vector<double> ticks;
  ticks.reserve(iters);
  int bad = 0;
  for (int i = 0; i < iters; ++i) {
    @autoreleasepool {
      MTLComputePassDescriptor* pd = [MTLComputePassDescriptor computePassDescriptor];
      pd.sampleBufferAttachments[0].sampleBuffer = sbuf;
      pd.sampleBufferAttachments[0].startOfEncoderSampleIndex = 0;
      pd.sampleBufferAttachments[0].endOfEncoderSampleIndex = 1;
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDescriptor:pd];
      if (!enc) return @"computeCommandEncoderWithDescriptor returned nil";
      [enc setComputePipelineState:pso];
      [enc setBuffer:buf offset:0 atIndex:0];
      [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.status != MTLCommandBufferStatusCompleted) return @"counter command buffer did not complete";
      NSData* data = [sbuf resolveCounterRange:NSMakeRange(0, 2)];
      if (!data || data.length < 2 * sizeof(MTLCounterResultTimestamp)) {
        ++bad;
        continue;
      }
      const MTLCounterResultTimestamp* ts = (const MTLCounterResultTimestamp*)data.bytes;
      uint64_t a = ts[0].timestamp, b = ts[1].timestamp;
      if (a == MTLCounterErrorValue || b == MTLCounterErrorValue || b < a) {
        ++bad;
        continue;
      }
      ticks.push_back((double)(b - a));
    }
  }

  uint64_t mach1a = mach_absolute_time();
  [dev sampleTimestamps:&cpu1 gpuTimestamp:&gpu1];
  uint64_t mach1b = mach_absolute_time();

  out[@"counter_invalid_samples"] = @(bad);
  if (ticks.empty()) return @"no valid counter samples resolved";
  if (gpu1 <= gpu0 || cpu1 <= cpu0) return @"sampleTimestamps did not advance";

  // Decide whether the CPU timestamp is in mach ticks or nanoseconds by
  // comparing against mach_absolute_time over the same interval.
  double cpu_delta = (double)(cpu1 - cpu0);
  double mach_delta = 0.5 * ((double)(mach1a - mach0a) + (double)(mach1b - mach0b));
  double cpu_delta_ns;
  NSString* units;
  if (mach_delta > 0 && fabs(cpu_delta / mach_delta - 1.0) < 0.1) {
    cpu_delta_ns = ticks_to_ns((uint64_t)cpu_delta);
    units = @"mach_ticks";
  } else {
    cpu_delta_ns = cpu_delta;
    units = @"ns";
  }
  double period_ns = cpu_delta_ns / (double)(gpu1 - gpu0);
  out[@"timestamp_period_ns"] = @(period_ns);
  out[@"cpu_timestamp_units"] = units;
  NSMutableArray* us = [NSMutableArray arrayWithCapacity:ticks.size()];
  NSMutableArray* raw = [NSMutableArray arrayWithCapacity:ticks.size()];
  for (double t : ticks) {
    [us addObject:@(t * period_ns / 1000.0)];
    [raw addObject:@(t)];
  }
  out[@"counter_dispatch_us_samples"] = us;
  out[@"counter_dispatch_ticks_samples"] = raw;
  return nil;
}

char* mlxkda_measure_overhead(int iters) {
  @autoreleasepool {
    @try {
      NSMutableDictionary* out = [NSMutableDictionary dictionary];
      out[@"ok"] = @NO;
      out[@"iters"] = @(iters);
      out[@"gpu_timestamp_supported"] = @NO;
      out[@"timestamp_period_ns"] = [NSNull null];
      out[@"counter_dispatch_us_samples"] = [NSNull null];
      out[@"counter_error"] = [NSNull null];
      if (iters <= 0) {
        out[@"error"] = @"iters must be positive";
        return to_json(out);
      }
      id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
      if (!dev) {
        out[@"error"] = @"no Metal device";
        return to_json(out);
      }
      NSError* err = nil;
      id<MTLLibrary> lib = [dev newLibraryWithSource:kNoopSource options:make_compile_options() error:&err];
      id<MTLFunction> fn = [lib newFunctionWithName:@"mlxkda_noop"];
      id<MTLComputePipelineState> pso = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
      if (!pso) {
        out[@"error"] = [@"failed to build noop kernel: " stringByAppendingString:(err.localizedDescription ?: @"")];
        return to_json(out);
      }
      id<MTLCommandQueue> queue = [dev newCommandQueue];
      id<MTLBuffer> buf = [dev newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
      if (!queue || !buf) {
        out[@"error"] = @"failed to create command queue or buffer";
        return to_json(out);
      }

      // Warm up the queue, pipeline and driver paths before recording.
      const int warmup = MIN(10, iters);
      NSMutableArray* gpu_us = [NSMutableArray arrayWithCapacity:iters];
      NSMutableArray* cpu_us = [NSMutableArray arrayWithCapacity:iters];
      for (int i = 0; i < warmup + iters; ++i) {
        @autoreleasepool {
          id<MTLCommandBuffer> cb = [queue commandBuffer];
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          [enc setComputePipelineState:pso];
          [enc setBuffer:buf offset:0 atIndex:0];
          [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
          [enc endEncoding];
          uint64_t t0 = mach_absolute_time();
          [cb commit];
          [cb waitUntilCompleted];
          uint64_t t1 = mach_absolute_time();
          if (cb.status != MTLCommandBufferStatusCompleted) {
            out[@"error"] = [NSString stringWithFormat:@"command buffer failed: %@",
                                                       cb.error.localizedDescription ?: @"unknown"];
            return to_json(out);
          }
          if (i < warmup) continue;
          [gpu_us addObject:@((cb.GPUEndTime - cb.GPUStartTime) * 1e6)];
          [cpu_us addObject:@(ticks_to_ns(t1 - t0) / 1000.0)];
        }
      }
      out[@"empty_dispatch_us_samples"] = gpu_us;
      out[@"cpu_roundtrip_us_samples"] = cpu_us;
      out[@"ok"] = @YES;

      // Optional counter path; failures here leave the results above intact.
      @try {
        NSString* cerr = measure_counter_path(dev, queue, pso, buf, iters, out);
        if (cerr) {
          out[@"counter_error"] = cerr;
          out[@"counter_dispatch_us_samples"] = [NSNull null];
        }
      } @catch (NSException* e) {
        out[@"counter_error"] = [NSString stringWithFormat:@"objc exception %@: %@", e.name, e.reason];
        out[@"counter_dispatch_us_samples"] = [NSNull null];
      }
      return to_json(out);
    } @catch (NSException* e) {
      return exception_json(e);
    }
  }
}
