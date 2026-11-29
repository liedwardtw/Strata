param(
    [ValidateSet('4k','256k')][string]$Case='4k',
    [ValidateSet('0','1')][string]$Dpp='0',
    [string]$Tag='dpp'
)
$ErrorActionPreference='Continue'
$sdk='C:\Users\liedw\Documents\deepseek-harness\XTX\repos\Strata-rdna3\.rocm-win\Lib\site-packages\_rocm_sdk_devel'
$env:PATH="$sdk\bin;$sdk\lib\llvm\bin;$env:PATH"
$env:GGML_HIP_NO_VMM='1'
$env:IK2_FLASH='1'; $env:IK2_FLASH_WMMA='1'; $env:IK2_FLASH_NW='8'; $env:IK2_FLASH_BN='32'
$env:IK2_ATTN_MMA='0'; $env:IK2_EXPERT_MMA='0'; $env:IK2_EXPERTS_PREFILL_WMMA='0'
$env:IK2_KV='int4'; $env:IK2_WMMA_GEMM='1'; $env:IK2_INT4_LAYERS='24'; $env:IK2_FIT_ACTUAL='1'
$env:IK2_DENSE_HOST='1'; $env:IK2_INT4_PREFILL='1'; $env:IK2_RESERVE_MIB='0'; $env:IK2_EC_ROOM_MIB='96'
$env:IK2_LG_CTX='1024'; $env:IK2_INT4_HEAD='1'; $env:IK2_INT4_HEAD_DECODE='1'
$env:IK2_GRAPH='1'; $env:IK2_GATE_FUSE='1'; $env:IK2_RMS_FUSE='1'
$env:IK2_INT4_DIR='D:\Inkling-data\int4-bin'; $env:IK2_INT4_DENSE_DIR='D:\Inkling-data\int4-dense-bin'
$env:IK2_ATTN_DPP=$Dpp
Remove-Item Env:IK2_ATTN_WIDELOAD -ErrorAction SilentlyContinue
$exe='C:\Users\liedw\Documents\deepseek-harness\XTX\repos\strata-ik2\build-hip-win\strata-ik2.exe'
$model='D:\Inkling-data\models\Inkling-2-Mini-UD-Q4_K_XL.gguf'
if ($Case -eq '4k') {
    $prompt='D:\Inkling-data\prompt-4k.txt'; $ctx='8192'; $gen='48'
} else {
    $prompt='D:\Inkling-data\prompt-scale-262144.txt'; $ctx='266240'; $gen='64'
}
$log="C:\Users\liedw\Documents\deepseek-harness\XTX\repos\strata-ik2\notes\attn-dpp-$Case-$Tag.log"
$args=@('--model',$model,'--tokens',"@$prompt",'--gen',$gen,'--prefill','4096','--ctx',$ctx,'--gpus','1')
# This harness does not surface Start-Process -PassThru ExitCode, so run through a tiny .bat that echoes it.
$quoted = $args | ForEach-Object { '"' + $_ + '"' }
$bat = Join-Path $env:TEMP "dpp-ab-$Case-$Tag.bat"
@('@echo off', ('"' + $exe + '" ' + ($quoted -join ' ')), 'echo SHELL_EXIT=%ERRORLEVEL%') | Set-Content -Path $bat -Encoding ASCII
"RUN $Case DPP=$Dpp LOG=$log BAT=$bat"
$p=Start-Process -FilePath $bat -RedirectStandardOutput $log -RedirectStandardError "$log.err" -PassThru -NoNewWindow
$killed=$false
if (-not $p.WaitForExit(420000)) { $p.Kill(); $p.WaitForExit(30000); $killed=$true }
"WRAPPER_KILLED=$killed"
if ($killed) { 'TIMEOUT_7MIN' }
Select-String -Path $log -Pattern 'SHELL_EXIT=','generation:','prompt:','generated:' -ErrorAction SilentlyContinue | ForEach-Object { $_.Line }
if ($killed -or -not (Select-String -Path $log -Pattern 'SHELL_EXIT=0' -Quiet)) { 'STDERR_TAIL:'; Get-Content "$log.err" -Tail 8 -ErrorAction SilentlyContinue }
