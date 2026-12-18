# BC-250 native GPU backend (fork-only). Included once from the top-level CMakeLists.txt so the
# fork touches upstream build files in a single line.

add_executable(native_gpu_shader_patcher_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/NativeGpuShaderPatcherTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/native_gpu/shaderPatcher.cpp"
)
target_include_directories(native_gpu_shader_patcher_tests PRIVATE ${inc_headers})

if(BUILD_TESTING)
	add_test(NAME native_gpu_shader_patcher COMMAND $<TARGET_FILE:native_gpu_shader_patcher_tests>)
	add_dependencies(kyty_tests native_gpu_shader_patcher_tests)
endif()

# Shader scanner test: synthetic gfx10 words only (no title's shader bytes), CPU only, so it runs on the dev
# machine too. shaderScanNative.cpp (shader.cpp's registry, xxHash) is the emulator's and is not part of it.
add_executable(native_gpu_shader_scan_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/NativeGpuShaderScanTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/native_gpu/shaderScan.cpp"
	"${KYTY_SOURCE_DIR}/graphics/native_gpu/shaderPatcher.cpp"
)
target_include_directories(native_gpu_shader_scan_tests PRIVATE ${inc_headers})

if(BUILD_TESTING)
	add_test(NAME native_gpu_shader_scan COMMAND $<TARGET_FILE:native_gpu_shader_scan_tests>)
	add_dependencies(kyty_tests native_gpu_shader_scan_tests)
endif()

# Mapping metadata and synchronization regressions run entirely on the CPU.
find_package(Threads REQUIRED)
add_executable(native_gpu_mapping_index_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/NativeGpuMappingIndexTests.cpp"
)
target_include_directories(native_gpu_mapping_index_tests PRIVATE ${inc_headers})
target_link_libraries(native_gpu_mapping_index_tests PRIVATE Threads::Threads)
if(BUILD_TESTING)
	add_test(NAME native_gpu_mapping_index COMMAND $<TARGET_FILE:native_gpu_mapping_index_tests>)
	add_dependencies(kyty_tests native_gpu_mapping_index_tests)
endif()

if(LINUX)
	add_executable(native_gpu_mapping_sync_tests EXCLUDE_FROM_ALL
		"${KYTY_TESTS_DIR}/NativeGpuMappingSyncTests.cpp"
	)
	target_include_directories(native_gpu_mapping_sync_tests PRIVATE ${inc_headers})
	target_link_libraries(native_gpu_mapping_sync_tests PRIVATE Threads::Threads)
	target_link_options(native_gpu_mapping_sync_tests PRIVATE "-Wl,--wrap=ioctl")
	if(BUILD_TESTING)
		add_test(NAME native_gpu_mapping_sync COMMAND $<TARGET_FILE:native_gpu_mapping_sync_tests>)
		add_dependencies(kyty_tests native_gpu_mapping_sync_tests)
	endif()
endif()

# GEM backing is header-only; this hardware test skips cleanly off the board.
add_executable(native_gpu_gem_backing_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/NativeGpuGemBackingTests.cpp"
)
target_include_directories(native_gpu_gem_backing_tests PRIVATE ${inc_headers})

if(BUILD_TESTING)
	add_test(NAME native_gpu_gem_backing COMMAND $<TARGET_FILE:native_gpu_gem_backing_tests>)
	add_dependencies(kyty_tests native_gpu_gem_backing_tests)
endif()

# PM4 forwarder test: pure data transform (no hardware), so it runs everywhere including the dev
# machine.
add_executable(native_gpu_pm4_forwarder_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/NativeGpuPm4ForwarderTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/native_gpu/nativePm4.cpp"
	"${KYTY_SOURCE_DIR}/graphics/native_gpu/nativeSafeForms.cpp"
)
target_include_directories(native_gpu_pm4_forwarder_tests PRIVATE ${inc_headers})

if(BUILD_TESTING)
	add_test(NAME native_gpu_pm4_forwarder COMMAND $<TARGET_FILE:native_gpu_pm4_forwarder_tests>)
	add_dependencies(kyty_tests native_gpu_pm4_forwarder_tests)
endif()

# Safe-forms scan (nativeSafeForms.h): which PM4 the stock CP runs as written. Synthetic packets, CPU only;
# nativePm4.cpp is linked for the UCONFIG list the module mirrors (Pm4Forwarder::UconfigAllowed).
add_executable(native_gpu_safe_forms_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/NativeGpuSafeFormsTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/native_gpu/nativeSafeForms.cpp"
	"${KYTY_SOURCE_DIR}/graphics/native_gpu/nativePm4.cpp"
)
target_include_directories(native_gpu_safe_forms_tests PRIVATE ${inc_headers})

if(BUILD_TESTING)
	add_test(NAME native_gpu_safe_forms COMMAND $<TARGET_FILE:native_gpu_safe_forms_tests>)
	add_dependencies(kyty_tests native_gpu_safe_forms_tests)
endif()

# What our CPU work on a title's frame costs, on its recorded buffers (nativeRecord.h). Not a ctest: the recordings are
# the titles' data and stay on the machine that made them.
if(LINUX)
	add_executable(native_gpu_frame_replay EXCLUDE_FROM_ALL
		"${KYTY_TESTS_DIR}/NativeGpuFrameReplay.cpp"
		"${KYTY_SOURCE_DIR}/graphics/native_gpu/nativePassthrough.cpp"
		"${KYTY_SOURCE_DIR}/graphics/native_gpu/nativeSafeForms.cpp"
		"${KYTY_SOURCE_DIR}/graphics/native_gpu/nativePm4.cpp"
	)
	target_include_directories(native_gpu_frame_replay PRIVATE ${inc_headers})
endif()

# Hang watchdog decisions (nativeWatch.h): header-only and pure, so it runs everywhere.
add_executable(native_gpu_watch_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/NativeGpuWatchTests.cpp"
)
target_include_directories(native_gpu_watch_tests PRIVATE ${inc_headers})

if(BUILD_TESTING)
	add_test(NAME native_gpu_watch COMMAND $<TARGET_FILE:native_gpu_watch_tests>)
	add_dependencies(kyty_tests native_gpu_watch_tests)
endif()

# Which buffers go ahead of a graphics buffer being forwarded (nativeJobsAhead.h): header-only and pure.
add_executable(native_gpu_jobs_ahead_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/NativeGpuJobsAheadTests.cpp"
)
target_include_directories(native_gpu_jobs_ahead_tests PRIVATE ${inc_headers})

if(BUILD_TESTING)
	add_test(NAME native_gpu_jobs_ahead COMMAND $<TARGET_FILE:native_gpu_jobs_ahead_tests>)
	add_dependencies(kyty_tests native_gpu_jobs_ahead_tests)
endif()

# The root helper (tools/bc250-lodhw): the privileged registers the native backend needs (LOD
# statistics, KFD TLB flushes). Built with the emulator and shipped next to it with its service
# and installer (sudo ./install-helper.sh).
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
	add_executable(kyty-lodhw "${CMAKE_CURRENT_SOURCE_DIR}/tools/bc250-lodhw/kyty-lodhw.c")
	target_link_libraries(kyty-lodhw PRIVATE Threads::Threads)
	cmake_language(DEFER CALL add_dependencies kyty_emulator kyty-lodhw)
	install(TARGETS kyty-lodhw DESTINATION .)
	install(PROGRAMS "${CMAKE_CURRENT_SOURCE_DIR}/tools/bc250-lodhw/install-helper.sh" DESTINATION .)
	install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/tools/bc250-lodhw/kyty-lodhw.service" DESTINATION .)
	# What the Steam shortcuts (the Decky plugin adds them) start: unloads Steam, boot and exit videos.
	install(PROGRAMS "${CMAKE_CURRENT_SOURCE_DIR}/tools/kytyps5-native/kytyps5-run.sh" DESTINATION .)
	# Called by it: turns the Decky plugins off while the game runs and back on after.
	install(PROGRAMS "${CMAKE_CURRENT_SOURCE_DIR}/tools/kytyps5-native/kytyps5-decky.py" DESTINATION .)
endif()
