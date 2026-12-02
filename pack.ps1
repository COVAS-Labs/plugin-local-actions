$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    $buildDir = if ($env:CMAKE_BUILD_DIR) {
        $env:CMAKE_BUILD_DIR
    } elseif ($env:LLAMA_PREBUILT_DIR) {
        'build/prebuilt'
    } else {
        'b'
    }
    $configure = @(
        '-S', 'native_src', '-B', $buildDir,
        '-DCMAKE_BUILD_TYPE=Release',
        "-DOUTPUT_NATIVE_DIR=$(Join-Path $PWD 'native')",
        "-DLLAMA_SOURCE_DIR=$env:LLAMA_SOURCE_DIR",
        "-DLLAMA_PREBUILT_DIR=$env:LLAMA_PREBUILT_DIR"
    )
    if ($env:VULKAN_SDK) {
        $configure += @(
            "-DVulkan_INCLUDE_DIR=$(Join-Path $env:VULKAN_SDK 'Include')",
            "-DVulkan_LIBRARY=$(Join-Path $env:VULKAN_SDK 'Lib/vulkan-1.lib')",
            "-DVulkan_GLSLC_EXECUTABLE=$(Join-Path $env:VULKAN_SDK 'Bin/glslc.exe')"
        )
    }

    & cmake @configure
    if ($LASTEXITCODE -ne 0) { throw "CMake configure failed ($LASTEXITCODE)" }
    & cmake --build $buildDir --config Release --parallel
    if ($LASTEXITCODE -ne 0) { throw "CMake build failed ($LASTEXITCODE)" }
    & cmake --install $buildDir --config Release
    if ($LASTEXITCODE -ne 0) { throw "CMake install failed ($LASTEXITCODE)" }

    if ($env:SKIP_PIP -ne '1') {
        if (Test-Path -LiteralPath './deps') {
            Remove-Item -LiteralPath './deps' -Recurse -Force
        }
        & python -m pip install --no-deps --upgrade --target ./deps -r requirements.txt
        if ($LASTEXITCODE -ne 0) { throw "pip install failed ($LASTEXITCODE)" }
    }

    $files = @('cn-plugin-action-router.py', 'manifest.json', '__init__.py', 'lookup.json', 'requirements.txt')
    $directories = @('router_runtime', 'model', 'native', 'deps')
    foreach ($file in $files) {
        if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { throw "Missing file: $file" }
    }
    foreach ($directory in $directories) {
        if (-not (Test-Path -LiteralPath $directory -PathType Container)) { throw "Missing directory: $directory" }
    }

    New-Item -ItemType Directory -Force -Path 'dist' | Out-Null
    Compress-Archive -LiteralPath ($files + $directories) -CompressionLevel Fastest -Force `
        -DestinationPath 'dist/cn-plugin-action-router.zip'
}
finally {
    Pop-Location
}
