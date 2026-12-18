# Exercise a real muted WPF surface, using only local fixture video.
param($manifest, $session, $player, $result)
. $player $manifest $session
$window.Opacity = 0
$window.ShowInTaskbar = $false
$window.ShowActivated = $false
$Video.IsMuted = $true
$check = @{Step=0; Deadline=[DateTime]::Now.AddSeconds(24)}
$timer.add_Tick({
    try {
        if ([DateTime]::Now -gt $check.Deadline) {
            throw "Timeout step $($check.Step) / $($ReviewMessage.Text) / $($Hint.Text) / $($NoteTitle.Text)"
        }
        if (!$state.Ready -or !$review.Clock -or $review.Pending.Count) { return }
        switch ($check.Step) {
            0 {
                Set-ReviewFrame 8
                $check.Step++
            }
            1 {
                if (!$Still.Source -or (Get-CurrentFrame) -ne 8) { throw 'No paused frame' }
                [void](Invoke-ReviewKey ([pscustomobject]@{Key='Right';Handled=$false}))
                if ((Get-CurrentFrame) -ne 9) { throw 'Arrow did not step' }
                Set-Range 'In'
                Set-ReviewFrame 16
                Set-Range 'Out'
                Show-Panel $true
                $Comment.Text = '  '
                Save-Comment
                if ($review.Saving) { throw 'Blank note accepted' }
                $Comment.Text = "Frame $([char]0x0457)"
                Save-Comment
                $check.Step++
            }
            2 {
                if ($review.Notes.Count -ne 1) { throw "Save failed: $($ReviewMessage.Text)" }
                Show-Panel $false
                $Decision.RaiseEvent([Windows.RoutedEventArgs]::new([Windows.Controls.Button]::ClickEvent))
                $check.Step++
            }
            3 {
                if ($review.Notes[0].status -ne 'resolved') { throw 'Decision lost' }
                Compare-Version $true
                $check.Step++
            }
            4 {
                if ($Versions.SelectedIndex -ne 0 -or (Get-CurrentFrame) -ne 16) { throw 'Comparison moved the clock' }
                if ($review.In -ne 9 -or $review.Out -ne 16) { throw 'Comparison lost the range' }
                Compare-Version $true
                $check.Step++
            }
            5 {
                Move-Note -1
                if ((Get-CurrentFrame) -ne 9) { throw 'Marker jump failed' }
                [void](Invoke-ReviewKey ([pscustomobject]@{Key='Return';Handled=$false}))
                if ($review.Notes[0].status -ne 'resolved' -or @($review.Pending.Values | Where-Object { $_.action -eq 'decision' }).Count) { throw 'Enter changed a note' }
                [void](Invoke-ReviewKey ([pscustomobject]@{Key='F1';Handled=$false}))
                if (!$Help.IsVisible -or $HelpText.Text -notmatch 'Shift\+Tab') { throw 'Help missing' }
                [void](Invoke-ReviewKey ([pscustomobject]@{Key='Escape';Handled=$false}))
                if ($Help.IsVisible -or !$ReviewPanel.IsVisible) { throw 'Esc should close help first' }
                Switch-Loop
                if ($Loop.Content -ne 'looping') { throw 'Loop label' }
                $check.Looped = [DateTime]::Now.AddSeconds(1.5)
                $check.Step++
            }
            6 {
                if ([DateTime]::Now -lt $check.Looped) { return }
                $at = Get-CurrentFrame
                if (!$review.Loop -or !$state.Playing -or $state.Ended -or $at -gt 20) { throw "Loop escaped at F$at" }
                [void](Invoke-ReviewKey ([pscustomobject]@{Key='P';Handled=$false;Modifiers='Control'}))
                if (!$Projects.IsVisible) { throw 'Projects tab did not open' }
                $check.Step++
            }
            7 {
                $target = $ProjectList.Items | Where-Object { $_.Row.name -eq 'second' } | Select-Object -First 1
                if (!$target -or !($ProjectList.Items | Where-Object { $_.Row.current })) { throw "Project list: $($Requirements.Text)" }
                if ($Requirements.Text -notlike 'Player ready*') { throw $Requirements.Text }
                $ProjectList.SelectedItem = $target
                [void](Invoke-ReviewKey ([pscustomobject]@{Key='Return';Handled=$false}))
                $check.Step++
            }
            8 {
                if ($Projects.IsVisible -or $state.Items.Count -ne 1 -or $SessionPath -notlike '*second*') { return }
                if ($review.Notes.Count) { throw 'Notes leaked from the previous project' }
                [IO.File]::WriteAllText($result,'passed')
                $window.Close()
            }
        }
    } catch {
        [IO.File]::WriteAllText($result,"$_ $($_.ScriptStackTrace)")
        $window.Close()
    }
})
$window.add_Closed({ $window.Dispatcher.InvokeShutdown() })
$window.Show()
$timer.Start()
[Windows.Threading.Dispatcher]::Run()
