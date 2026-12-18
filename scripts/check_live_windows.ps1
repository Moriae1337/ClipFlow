# Run with Windows PowerShell -STA and two browser-compatible local MP4s longer than four seconds.
param([Parameter(Mandatory=$true)][string]$First, [Parameter(Mandatory=$true)][string]$Second)
$ErrorActionPreference='Stop'
$manifest = [IO.Path]::GetTempFileName()
$cueFile = [IO.Path]::GetTempFileName()
$one = @{id='one';path=(Resolve-Path -LiteralPath $First).Path;name='Original'}
$two = @{id='two';path=(Resolve-Path -LiteralPath $Second).Path;name='Grade'}
$one.marker = $cueFile
$two.marker = $cueFile + '.second'
function Save-Entries($entries) {
    [IO.File]::WriteAllText($manifest,(ConvertTo-Json -InputObject $entries))
}
function Wait-Until($check) {
    $limit = [DateTime]::Now.AddSeconds(6)
    while (!( & $check )) {
        $loop = [Windows.Threading.DispatcherFrame]::new()
        [void][Windows.Threading.Dispatcher]::CurrentDispatcher.BeginInvoke([Windows.Threading.DispatcherPriority]::Background,[action]{$loop.Continue=$false})
        [Windows.Threading.Dispatcher]::PushFrame($loop)
        Start-Sleep -Milliseconds 30
        if ([DateTime]::Now -gt $limit) { throw "Media timeout: $check / $($Hint.Text) / $($state.Current) / $($Video.Position.TotalSeconds)" }
    }
}
try {
    Save-Entries @()
    . "$PSScriptRoot/../clipflow/interfaces/commands/live.ps1" $manifest
    $window.Opacity=0
    $window.ShowInTaskbar=$false
    $window.ShowActivated=$false
    $window.Show()
    $timer.Start()
    Read-Revisions
    if ($state.Current -or $state.Items.Count) {throw 'Unexpected clip'}
    Switch-Tracking
    if (!$TrackAgent.IsChecked) {throw 'Could not arm tracking before the first render'}
    Switch-Tracking
    Save-Entries @($one)
    Read-Revisions
    Wait-Until {$state.Ready}
    Write-Output "Initial revision $($state.Current) / duration $($Seek.Maximum)"
    $Video.IsMuted=$true
    Set-Playback $true
    Wait-Until {$Video.Position.TotalSeconds -gt 0.3}
    Set-Playback $false
    $Video.Position = [TimeSpan]::FromSeconds(3.0)
    Wait-Until {[math]::Abs($Video.Position.TotalSeconds-3) -lt 0.1}
    Save-Entries @($one,$two)
    Read-Revisions
    Wait-Until {$state.Ready -and $state.Current -eq 'two'}
    Write-Output "Loaded $($Video.Source) desired $($state.At) actual $($Video.Position.TotalSeconds) duration $($Video.NaturalDuration)"
    Wait-Until {[math]::Abs($Video.Position.TotalSeconds-3) -lt 0.1}
    if ($state.Playing) {throw 'Unexpected auto-play'}
    Write-Output "Paused version switch: $($state.Current) at $($Video.Position.TotalSeconds)"
    Set-Playback $true
    Save-Entries @($two,$one)
    Read-Revisions
    Wait-Until {$state.Ready -and $state.Current -eq 'one' -and $Video.Position.TotalSeconds -gt 3.2}
    Write-Output "Running version switch: $($state.Current) at $($Video.Position.TotalSeconds)"
    $Follow.IsChecked=$false
    Save-Entries @($one,$two)
    Read-Revisions
    if ($state.Current -ne 'one') {throw 'Follow disabled but player switched'}
    Set-Playback $false
    [IO.File]::WriteAllText($cueFile,'{"seconds":1.25,"point":[0.4,0.5],"note":"Check contrast","action":"test","updated":123}')
    Read-Live
    Wait-Until {$Marker.Visibility -eq 'Visible'}
    if ($Video.Position.TotalSeconds -lt 3 -or $Arrow.Visibility -ne 'Collapsed') { throw 'Marker moved viewer' }
    Switch-Details
    if ($EventNote.Text -ne 'Check contrast' -or !$Details.IsVisible) {throw 'Note missing'}
    Save-Entries @($one)
    Read-Revisions
    Switch-Tracking
    Wait-Until {$Arrow.Visibility -eq 'Visible' -and [math]::Abs($Video.Position.TotalSeconds-1.25) -lt 0.1}
    [IO.File]::WriteAllText($cueFile,'{"seconds":2.75,"note":"Third","action":"test","updated":125,"recent":[{"seconds":0.5,"note":"Second","action":"test","updated":124}]}')
    Read-Live
    Wait-Until {$EventNote.Text -eq 'Second' -and [math]::Abs($Video.Position.TotalSeconds-0.5) -lt 0.1}
    Wait-Until {$EventNote.Text -eq 'Third' -and [math]::Abs($Video.Position.TotalSeconds-2.75) -lt 0.1}
    if ($state.Playing -or !$Details.IsVisible) { throw 'Tracking disturbed the note or started playback' }
    Switch-Tracking
    [IO.File]::WriteAllText($cueFile,'{"seconds":1,"note":"Detached","action":"test","updated":126}')
    Read-Live
    Wait-Until {$EventNote.Text -eq 'Detached'}
    if ([math]::Abs($Video.Position.TotalSeconds-2.75) -gt 0.1) {throw 'Detached viewer still follows'}
    Switch-Tracking
    Wait-Until {[math]::Abs($Video.Position.TotalSeconds-1) -lt 0.1}
    $Seek.Value = 3
    if ($TrackAgent.IsChecked) {throw 'Manual seek did not detach'}
    Switch-Tracking
    Save-Entries @($one,$two)
    Read-Revisions
    Wait-Until {$state.Ready -and $state.Current -eq 'two' -and $Marker.Visibility -eq 'Collapsed'}
    if (!$TrackAgent.IsChecked -or $Video.Position.TotalSeconds -gt 0.1) {throw 'Stale marker after version change'}
    [IO.File]::WriteAllText($two.marker,'{"seconds":3.5,"note":"New clip","action":"test","updated":127}')
    Read-Live
    Wait-Until {[math]::Abs($Video.Position.TotalSeconds-3.5) -lt 0.1}
    Start-ManualPlayback $false
    if ($TrackAgent.IsChecked -or !$state.Playing) {throw 'Play did not detach'}
    Write-Output 'Tracking passed: arm, follow burst, update note, detach, seek, new revision and play.'
} finally {
    if ($window) { $window.Close() }
    if ($two.marker) { Remove-Item -LiteralPath $two.marker -ErrorAction SilentlyContinue }
    Remove-Item -LiteralPath $manifest,$cueFile
}
