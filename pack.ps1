$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    $files = @('cn-plugin-action-router.py', 'manifest.json', '__init__.py', 'lookup.json', 'requirements.txt')
    $modelFiles = @('model/freeze.json', 'model/model-q4_k_m.gguf', 'model/router-adapter.gguf',
        'model/response-adapter.gguf', 'model/granite-embedding-97m-q8_0.gguf')
    $freeze = Get-Content -LiteralPath 'model/freeze.json' -Raw -Encoding UTF8 | ConvertFrom-Json
    foreach ($key in @('qa_adapter', 'event_adapter')) {
        $property = $freeze.PSObject.Properties[$key]
        if ($null -ne $property) {
            $modelFiles += "model/$($property.Value)"
        }
    }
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

    New-Item -ItemType Directory -Force -Path 'dist' | Out-Null
    $archivePath = Join-Path $PWD 'dist/cn-plugin-action-router.zip'
    if (Test-Path -LiteralPath $archivePath) {
        Remove-Item -LiteralPath $archivePath -Force
    }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $archive = [System.IO.Compression.ZipFile]::Open($archivePath, [System.IO.Compression.ZipArchiveMode]::Create)
    try {
        $runtimeFiles = Get-ChildItem -LiteralPath $directories -File -Recurse |
            Where-Object { $_.Extension -ne '.pyc' -and $_.FullName -notmatch '[\\/](?:__pycache__|\.pytest_cache|\.cache)[\\/]' }
        $entries = $files + $modelFiles + @($runtimeFiles | ForEach-Object {
            [System.IO.Path]::GetRelativePath($PWD.Path, $_.FullName).Replace('\', '/')
        })
        foreach ($file in $entries) {
            $compression = if ($file.EndsWith('.gguf')) {
                [System.IO.Compression.CompressionLevel]::NoCompression
            } else {
                [System.IO.Compression.CompressionLevel]::Fastest
            }
            [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
                $archive, (Join-Path $PWD $file), $file, $compression
            ) | Out-Null
        }
    }
    finally {
        $archive.Dispose()
    }

    try {
        & python scripts/verify_package.py $archivePath
        if ($LASTEXITCODE -ne 0) { throw "Package verification failed ($LASTEXITCODE)" }
    }
    catch {
        Remove-Item -LiteralPath $archivePath -Force
        throw
    }
}
finally {
    Pop-Location
}
