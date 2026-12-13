$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    $files = @('cn-plugin-action-router.py', 'manifest.json', '__init__.py', 'lookup.json', 'requirements.txt')
    $freeze = Get-Content -LiteralPath 'model/freeze.json' -Raw -Encoding UTF8 | ConvertFrom-Json
    $modelFiles = @('model/freeze.json', 'model/model-q4_k_m.gguf', "model/$($freeze.router_adapter)",
        "model/$($freeze.response_adapter)", "model/$($freeze.qa_adapter)", "model/$($freeze.event_adapter)",
        "model/$($freeze.embedder)")
    foreach ($file in ($files + $modelFiles)) {
        if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { throw "Missing file: $file" }
    }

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

    $directories = @('router_runtime', 'native')
    foreach ($directory in $directories) {
        if (-not (Test-Path -LiteralPath $directory -PathType Container)) { throw "Missing directory: $directory" }
    }

    $packagePath = Join-Path $PWD 'dist/cn-plugin-action-router'
    if (Test-Path -LiteralPath $packagePath) {
        Remove-Item -LiteralPath $packagePath -Recurse -Force
    }
    try {
        New-Item -ItemType Directory -Force -Path $packagePath | Out-Null
        $runtimeFiles = Get-ChildItem -LiteralPath $directories -File -Recurse |
            Where-Object { $_.Extension -ne '.pyc' -and $_.FullName -notmatch '[\\/](?:__pycache__|\.pytest_cache|\.cache)[\\/]' }
        $entries = $files + $modelFiles + @($runtimeFiles | ForEach-Object {
            [System.IO.Path]::GetRelativePath($PWD.Path, $_.FullName)
        })
        foreach ($file in $entries) {
            $destination = Join-Path $packagePath $file
            New-Item -ItemType Directory -Force -Path (Split-Path -Parent $destination) | Out-Null
            Copy-Item -LiteralPath $file -Destination $destination
        }

        & python scripts/verify_package.py $packagePath
        if ($LASTEXITCODE -ne 0) { throw "Package verification failed ($LASTEXITCODE)" }
    }
    catch {
        if (Test-Path -LiteralPath $packagePath) {
            Remove-Item -LiteralPath $packagePath -Recurse -Force
        }
        throw
    }
}
finally {
    Pop-Location
}
