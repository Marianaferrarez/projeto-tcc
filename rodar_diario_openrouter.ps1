# Rodada diária dos pilotos da OpenRouter (agendada no Agendador de Tarefas
# do Windows como "TCC - pilotos OpenRouter"). Cada execução usa a cota
# gratuita do dia e continua de onde parou. Quando os 3 modelos chegam a
# 30 agentes, a tarefa se remove sozinha.
#
# Registro de cada execução: resultados\modelos\agendamento.log

$ErrorActionPreference = "Continue"
$projeto = $PSScriptRoot
$python = "C:\Users\Mari\AppData\Local\Programs\Python\Python313\python.exe"
$log = Join-Path $projeto "resultados\modelos\agendamento.log"
$tarefa = "TCC - pilotos OpenRouter"

Set-Location $projeto
$env:PYTHONIOENCODING = "utf-8"
Add-Content -Path $log -Encoding utf8 -Value "`n===== $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') execução agendada"

# Encerra coletas antigas que tenham sobrado (ex.: quando o limite de 3 h da
# tarefa encerra este script mas não o Python, ou depois de uma suspensão),
# para não haver duas coletas gravando no mesmo CSV.
$antigos = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -match "rodar_modelos_openrouter\.py|gerar_agentes\.py.*--backend openrouter" }
foreach ($p in $antigos) {
    Add-Content -Path $log -Encoding utf8 -Value "Encerrando coleta antiga ainda aberta (PID $($p.ProcessId), iniciada em $($p.CreationDate))."
    Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue
}
& $python -u rodar_modelos_openrouter.py --n 30 --intervalo 8 *>&1 | ForEach-Object { "$_" } | Add-Content -Path $log -Encoding utf8

# Conta os agentes de cada modelo; se todos completaram, remove a tarefa.
$completos = $true
foreach ($m in "nemotron35_super", "nemotron3_ultra", "gemma4_31b") {
    $csv = Join-Path $projeto "resultados\modelos\$m.csv"
    $n = 0
    if (Test-Path $csv) { $n = [Math]::Max(0, (Get-Content $csv -Encoding utf8 | Measure-Object -Line).Lines - 1) }
    if ($n -lt 30) { $completos = $false }
}
if ($completos) {
    Add-Content -Path $log -Encoding utf8 -Value "Todos os modelos com 30 agentes. Tarefa agendada removida."
    Unregister-ScheduledTask -TaskName $tarefa -Confirm:$false
}
