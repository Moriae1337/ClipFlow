# Exercise the production window hook on a hidden, muted STA window.
param($manifest, $session, $player, $ready)
. $player $manifest $session
$window.Opacity = 0
$window.ShowInTaskbar = $false
$window.ShowActivated = $false
$Video.IsMuted = $true
Switch-Tracking
Switch-Details
$deadline = [DateTime]::Now.AddSeconds(32)
$timer.add_Tick({
    if ($TrackAgent.IsChecked -and $state.Ready -and $Versions.Items.Count -eq 2 -and $Versions.SelectedIndex -eq 0 -and
        $TaskLine.Text -like '*review_edit.frames / done*' -and
        $Recent.Text -like '*export_edit.timeline*' -and
        [math]::Abs($Video.Position.TotalSeconds - 2.5) -lt 0.08) {
        [IO.File]::WriteAllText($ready, 'passed')
        $window.Close()
    } elseif ([DateTime]::Now -gt $deadline) {
        [IO.File]::WriteAllText($ready, "Timeout: $($TaskLine.Text) / $($Recent.Text) / $($Hint.Text) / $($Video.Position)")
        $window.Close()
    }
})
$window.add_Closed({ $window.Dispatcher.InvokeShutdown() })
$window.Show()
[IO.File]::WriteAllText($ready, 'ready')
$timer.Start()
[Windows.Threading.Dispatcher]::Run()
