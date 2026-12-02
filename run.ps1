<#
.SYNOPSIS
    Delegates to the unified start.bat launcher (no automatic background scan unless --scan is passed).
#>
& (Join-Path $PSScriptRoot "start.bat") @args
