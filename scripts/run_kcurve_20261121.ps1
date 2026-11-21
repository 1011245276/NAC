$ErrorActionPreference = "Stop"
Set-Location "f:\codex\NAC\nac_project"

foreach ($k in @(3, 5, 4, 6)) {
    foreach ($m in @("ttc", "nac")) {
        $t0 = Get-Date
        Write-Host "[$($t0.ToString('HH:mm:ss'))] START K=$k arm=$m"
        python nac_fair_experiment.py --test_set cifar10 --counterattack $m `
            --test_eps 4 --test_numsteps 10 --test_stepsize 1 `
            --ttc_eps 4 --ttc_numsteps $k --ttc_stepsize 1 `
            --tau_thres 0.2 --beta 2.0 --batch_size 64 --seed 0 `
            --outdir ./results/kcurve
        $dt = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
        Write-Host "[$((Get-Date).ToString('HH:mm:ss'))] END K=$k arm=$m elapsed=${dt}min"
    }
}
Write-Host "ALL DONE"
