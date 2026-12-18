# The parent reads JSON from stdout after the window handshake. Only this UI can open an editor.
foreach ($name in 'OpenFile','ShowNotes','Still','ReviewPanel','Dismiss','Decision','Jump','CompareNote','NoteList','NoteTitle','NoteBody','Editor','SaveNote','Comment','ReviewMessage','Ticks','Mark','Loop','Help','HelpText','ShowHelp','Projects','ProjectAll','ProjectFilter','Requirements','ProjectList','SessionList','ShowProjects','ShowSettings','SettingsView','SettingsFile','SettingsSystem','SettingList','SettingTitle','SettingHelp','SettingValue','BrowseSetting','SaveSetting','ClearSetting','SettingSource','SettingMessage') {
    Set-Variable -Name $name -Value $window.FindName($name)
}
$review = @{
    Seq=0; Pending=@{}; Sent=@{}; Temp=[IO.Path]::GetDirectoryName($Playlist)
    Notes=@(); Index=$null; Clock=$null; Editing=$false; Loop=$false
    Previous=$null; JumpAt=$null; Stamp=''; FrameSeq=0; Saving=$false
}
$responses = [Windows.Threading.DispatcherTimer]::new()
$responses.Interval = [TimeSpan]::FromMilliseconds(24)

function Send-Review($Action,$Data) {
    $review.Seq++
    $Data.action = $Action
    $Data.revision = $state.Current
    $Data.seq = $review.Seq
    if ($Action -eq 'frame') { $review.FrameSeq = $Data.seq }
    $review.Pending[$Data.seq] = $Data
    $review.Sent[$Data.seq] = [DateTime]::UtcNow
    [Console]::Out.WriteLine((ConvertTo-Json -InputObject $Data -Compress))
    [Console]::Out.Flush()
    $responses.Start()
}

$HelpText.Text = @'
PLAYBACK
  Space          play / pause
  Home / End     first / last frame
  Left / Right   one frame     + Shift  ten frames
                 + Ctrl  one second     + Alt  previous / next cut

NOTES
  M              comment on this frame or the [ ] range
  [ / ]          set In / Out     L  loop range     Esc  clear
  N              list notes: compare, open original, resolve
  Up / Down      previous / next note

PROJECTS AND SETTINGS
  Ctrl+P         list projects and earlier sessions, open one here
  Ctrl+,         folders, models and tools; system check

VERSIONS
  Tab            previous version at the same moment
  Shift+Tab      V00 at the same moment
  Ctrl+O         open a video as a new V00 (or drop a file)

AGENT
  G              follow the agent     I  last agent note

Notes stay on this computer. The agent reads them at its next
review and may reply. Only you resolve a note.
'@
$messages = [Windows.Threading.DispatcherTimer]::new()
$messages.Interval = [TimeSpan]::FromSeconds(5)
$messages.add_Tick({ $messages.Stop(); $ReviewMessage.Text = '' })

function Show-Message([string]$Text) {
    $ReviewMessage.Text = $Text
    $messages.Stop()
    $messages.Start()
}

function Switch-Help {
    $Help.Visibility = if ($Help.IsVisible) { 'Collapsed' } else { 'Visible' }
}

function Format-Stamp($Seconds) {
    if (!$Seconds) { return '--.-- --:--' }
    return [DateTimeOffset]::FromUnixTimeMilliseconds([long]([double]$Seconds * 1000)).LocalDateTime.ToString('dd.MM HH:mm')
}

function Show-Projects {
    if ($review.Editing) { return }
    if ($state.Ready) { Set-Playback $false }
    $Help.Visibility = $SettingsView.Visibility = 'Collapsed'
    $Projects.Visibility = 'Visible'
    $Requirements.Text = 'Reading projects...'
    Send-Review 'projects' @{}
    [void]$ProjectFilter.Focus()
}

function Show-Settings {
    if ($review.Editing) { return }
    if ($state.Ready) { Set-Playback $false }
    $Help.Visibility = $Projects.Visibility = 'Collapsed'
    $SettingsView.Visibility = 'Visible'
    $SettingMessage.Text = ''
    $SettingsSystem.Text = 'Checking...'
    Send-Review 'settings' @{}
    [void]$SettingList.Focus()
}

function Hide-Settings {
    $SettingsView.Visibility = 'Collapsed'
    [void]$window.Focus()
}

function Join-Lines($Lines) { return ($Lines -join [Environment]::NewLine) }

function Fill-Settings($Result) {
    $key = $SettingList.SelectedItem.Row.key
    if ($Result.saved) { $key = $Result.saved }
    $SettingsFile.Text = "saved in $($Result.file)"
    $SettingList.Items.Clear()
    foreach ($row in @($Result.settings)) {
        $value = if ($row.value) { $row.value } else { '(default)' }
        $flag = switch ($row.status) { 'ok' { '' } 'default' { '' } default { "  [$($row.status)]" } }
        if ($row.agent -and $row.agent -ne $row.value) { $flag += '  *agent' }
        $label = '{0,-8} {1,-21} {2}{3}' -f $row.group,$row.label,$value,$flag
        $i = $SettingList.Items.Add([pscustomobject]@{Label=$label;Row=$row})
        if ($row.key -eq $key) { $SettingList.SelectedIndex = $i }
    }
    if ($SettingList.SelectedIndex -lt 0 -and $SettingList.Items.Count) { $SettingList.SelectedIndex = 0 }
    $lines = @()
    $spaces = @($Result.workspaces.PSObject.Properties)
    $lines += if ($spaces.Count) { 'workspaces: ' + (($spaces | ForEach-Object { "$($_.Name) = $($_.Value)" }) -join ';  ') }
        else { 'workspaces: none registered (clipflow workspace add NAME PATH)' }
    $missing = @($Result.requirements | Where-Object { !$_.ok })
    $lines += if ($missing.Count) { $missing | ForEach-Object { "$($_.name): $($_.fix)" } }
        else { 'player: ' + (($Result.requirements | ForEach-Object { $_.name }) -join ', ') + ' found' }
    $SettingsSystem.Text = Join-Lines $lines
    Show-Setting
}

function Show-Setting {
    $row = $SettingList.SelectedItem.Row
    $BrowseSetting.IsEnabled = $SaveSetting.IsEnabled = $ClearSetting.IsEnabled = [bool]$row
    if (!$row) { return }
    $SettingTitle.Text = "$($row.label)   $($row.key)"
    $SettingHelp.Text = $row.help
    $SettingValue.Text = $row.value
    $BrowseSetting.Visibility = if ($row.kind -eq 'flag') { 'Collapsed' } else { 'Visible' }
    $notes = @()
    if ($row.agent) { $notes += "The Codex agent uses its own value: $($row.agent)" }
    if ($row.environment) { $notes += "This terminal overrides it with: $($row.environment)" }
    $SettingSource.Text = Join-Lines $notes
}

function Save-Setting([string]$Value) {
    $row = $SettingList.SelectedItem.Row
    if (!$row) { return }
    $SettingMessage.Text = 'Saving...'
    Send-Review 'setting' @{key=$row.key;value=$Value}
}

function Find-Setting {
    $row = $SettingList.SelectedItem.Row
    if (!$row) { return }
    if ($row.kind -eq 'dir') {
        Add-Type -AssemblyName System.Windows.Forms
        $picker = [System.Windows.Forms.FolderBrowserDialog]::new()
        $picker.Description = $row.label
        if ($SettingValue.Text -and [IO.Directory]::Exists($SettingValue.Text)) { $picker.SelectedPath = $SettingValue.Text }
        if ($picker.ShowDialog() -eq 'OK') { $SettingValue.Text = $picker.SelectedPath }
    } else {
        $picker = [Microsoft.Win32.OpenFileDialog]::new()
        if ($picker.ShowDialog($window)) { $SettingValue.Text = $picker.FileName }
    }
}

function Hide-Projects {
    $Projects.Visibility = 'Collapsed'
    [void]$window.Focus()
}

function Fill-Projects {
    $selected = $ProjectList.SelectedItem.Row.live
    $ProjectList.Items.Clear()
    $text = $ProjectFilter.Text.Trim()
    foreach ($row in @($review.Projects)) {
        if ($row.hidden -and !$ProjectAll.IsChecked -and !$row.current) { continue }
        if ($text -and $row.name -notlike "*$text*") { continue }
        $notes = if ($null -eq $row.open_notes) { '?' } else { $row.open_notes }
        $kind = switch ($row.kind) { 'live' { "$($row.versions) versions  $notes open" } 'previews' { "$($row.versions) previews" } default { 'unreadable' } }
        $mark = if ($row.current) { '>' } else { ' ' }
        $name = if ($row.name.Length -gt 26) { $row.name.Substring(0,25) + '~' } else { $row.name }
        $label = '{0} {1,-26}  {2}  {3}' -f $mark,$name,(Format-Stamp $row.modified),$kind
        if ($row.agent -and ([DateTimeOffset]::UtcNow.ToUnixTimeSeconds() - $row.agent) -lt 3600) { $label += '  agent active' }
        $i = $ProjectList.Items.Add([pscustomobject]@{Label=$label;Row=$row})
        if ($row.live -eq $selected -or (!$selected -and $row.current)) { $ProjectList.SelectedIndex = $i }
    }
    if ($ProjectList.SelectedIndex -lt 0 -and $ProjectList.Items.Count) { $ProjectList.SelectedIndex = 0 }
    Fill-Sessions
}

function Fill-Sessions {
    $SessionList.Items.Clear()
    $row = $ProjectList.SelectedItem.Row
    if (!$row) { return }
    if ($row.kind -eq 'previews') {
        [void]$SessionList.Items.Add([pscustomobject]@{Label='finished previews become versions';Id=$null})
        return
    }
    foreach ($item in @($row.session_rows)) {
        if (!$item) { continue }
        $now = if ($item.active) { '  (current)' } else { '' }
        $label = '{0}  {1} v  {2}{3}' -f (Format-Stamp $item.started),$item.versions,$item.title,$now
        $i = $SessionList.Items.Add([pscustomobject]@{Label=$label;Id=$item.id;Active=$item.active})
        if ($item.active) { $SessionList.SelectedIndex = $i }
    }
}

function Open-Project {
    $row = $ProjectList.SelectedItem.Row
    if (!$row) { return }
    $session = $SessionList.SelectedItem
    $data = @{path=$row.live}
    if ($session.Id -and !$session.Active) { $data.session = $session.Id }
    $Requirements.Text = "Opening $($row.name)..."
    Send-Review 'switch' $data
}

function Reset-Player {
    if ($state.Ready) { Set-Playback $false }
    $Video.Close()
    Hide-Still
    Clear-Range
    $review.Clock = $null
    $review.Pair = $review.Carry = $review.CompareId = $null
    $review.Stamp = ''
    $Ticks.Children.Clear()
    Update-Notes @()
    $Versions.Items.Clear()
    $state.Items = @()
    $state.Current = $state.Last = ''
    $state.Ready = $state.Playing = $state.Ended = $state.Loaded = $false
    $state.At = 0.0
    $state.FocusCall = $state.FocusKey = $state.MarkerFile = $state.Target = $state.ShownAt = $null
    $TrackAgent.IsChecked = $false
    $Follow.IsChecked = $true
    Read-Live
}

function Get-Position {
    if ($null -ne $review.Index -and $review.Clock) { return Get-FrameTime $review.Index }
    return $Video.Position.TotalSeconds
}

function Get-FrameTime([int]$Number) {
    if ($review.Clock.times) { return [double]$review.Clock.times[$Number] }
    return $Number / [double]$review.Clock.fps
}

function Get-FrameAt([double]$Seconds) {
    $last = [int]$review.Clock.count - 1
    if (!$review.Clock.times) {
        return [int][math]::Max(0.0,[math]::Min([double]$last,[math]::Floor($Seconds * $review.Clock.fps + 0.00001)))
    }
    $lo = 0
    $hi = $last
    while ($lo -lt $hi) {
        $mid = [int][math]::Ceiling(($lo + $hi) / 2)
        if ($review.Clock.times[$mid] -le $Seconds + 0.0000001) { $lo = $mid } else { $hi = $mid - 1 }
    }
    return $lo
}

function Get-CurrentFrame {
    if ($null -ne $review.Index) { return $review.Index }
    return Get-FrameAt $Video.Position.TotalSeconds
}

function Hide-Still {
    $review.Index = $null
    $review.Queued = $false
    $review.FrameSeq = 0
    $Still.Visibility = 'Collapsed'
    $Still.Source = $null
}

function Set-ReviewFrame([int]$Number) {
    if (!$state.Ready -or !$review.Clock) { return }
    $TrackAgent.IsChecked = $false
    $Follow.IsChecked = $false
    Set-Playback $false
    $state.Ended = $false
    $review.Index = [math]::Max(0,[math]::Min($Number,([int]$review.Clock.count - 1)))
    $Video.Position = [TimeSpan]::FromSeconds((Get-FrameTime $review.Index))
    if ($review.FrameSeq) { $review.Queued = $true } else {
        Send-Review 'frame' @{frame=$review.Index}
    }
    Update-Clock
}

function Sync-PausedFrame {
    if ($review.Align -and $state.Ready -and $review.Clock -and !$state.Playing -and !$TrackAgent.IsChecked) {
        $review.Align = $false
        Set-ReviewFrame (Get-FrameAt $state.At)
    }
}

function Clear-Range {
    $loops.Stop()
    $review.In = $review.Out = $null
    $review.Loop = $false
    $Loop.Content = 'loop'
    $ReviewMessage.Text = ''
}

function Start-Review {
    Hide-Still
    Clear-Range
    $review.Queued = $false
    $review.Clock = $null
    $review.Notes = @()
    $Ticks.Children.Clear()
    $review.Stamp = ''
    $Mark.IsEnabled = $Loop.IsEnabled = $false
    if (!$review.Editing) { $ReviewPanel.Visibility = 'Collapsed' }
    Send-Review 'load' @{}
}

function Update-Clock {
    if (!$review.Clock) {
        $Clock.Text = (Format-Clock $Video.Position.TotalSeconds) + ' / ' + (Format-Clock $Seek.Maximum)
        return
    }
    $n = Get-CurrentFrame
    $s = Get-FrameTime $n
    $ff = $n - (Get-FrameAt ([math]::Floor($s) + 0.0000001))
    if ((Get-FrameTime ($n-$ff)) -lt [math]::Floor($s) - 0.0000001) { $ff-- }
    $Clock.Text = '{0:00}:{1:00}:{2:00}:{3:00}  F{4}/{5}  {6:0.##}fps' -f [math]::Floor($s/3600),[math]::Floor($s/60%60),[math]::Floor($s%60),$ff,$n,$review.Clock.count,$review.Clock.fps
}

function Restart-Loop {
    $Video.Position = [TimeSpan]::FromSeconds((Get-FrameTime $review.In))
    $state.Ended = $false
    Set-Playback $true
}

function Switch-Loop {
    if (!$review.Clock) { return }
    if ($review.Loop) { $review.Loop = $false; $Loop.Content = 'loop'; $loops.Stop(); return }
    if ($null -eq $review.In -or $null -eq $review.Out) {
        Show-Message 'Set a range with [ and ] first.'
        return
    }
    $review.Loop = $true
    $loops.Start()
    $Loop.Content = 'looping'
    Restart-Loop
}

function Set-Range($Edge) {
    $n = Get-CurrentFrame
    Set-ReviewFrame $n
    $review[$Edge] = $n
    if ($null -ne $review.In -and $null -ne $review.Out -and $review.Out -lt $review.In) {
        $review.In,$review.Out = $review.Out,$review.In
    }
    Show-Message "IN F$($review.In)  OUT F$($review.Out)"
    Draw-Notes
}

function Get-NoteFrame($Note) {
    if ($Note.revision -eq $state.Current) { return $Note.frame }
    if ($Note.suggestion) { return $Note.suggestion.frame }
}

function Draw-Notes {
    $Ticks.Children.Clear()
    if (!$review.Clock) { return }
    $width = [math]::Max(1.0,$Rail.ActualWidth - 6)
    foreach ($note in $review.Notes) {
        $at = Get-NoteFrame $note
        if ($null -eq $at) { continue }
        $tick = [Windows.Controls.TextBlock]::new()
        $tick.Text = [char]0x25C6
        $tick.Foreground = switch ($note.status) {
            'resolved' {'#70787B'} 'in_progress' {'#77B7FF'} 'addressed' {'#68E09F'}
            'needs_review' {'#FF9678'} default {'#F0D06D'}
        }
        [Windows.Controls.Canvas]::SetLeft($tick, $width * (Get-FrameTime $at) / $review.Clock.duration - 2)
        [void]$Ticks.Children.Add($tick)
    }
    foreach ($at in @($review.In,$review.Out)) {
        if ($null -eq $at) { continue }
        $tick = [Windows.Controls.Border]::new()
        $tick.Background = '#9FCBFA'
        $tick.Width = 2; $tick.Height = 17
        [Windows.Controls.Canvas]::SetLeft($tick, $width * (Get-FrameTime $at) / $review.Clock.duration)
        [void]$Ticks.Children.Add($tick)
    }
}

function Sync-Notes {
    if (!$review.Clock -or !$SessionPath) { return }
    $db = [IO.Path]::Combine([IO.Path]::GetDirectoryName($SessionPath),'.feedback.sqlite3')
    $stamp = [IO.File]::GetLastWriteTimeUtc($db).Ticks
    if ($stamp -ne $review.Stamp) {
        $review.Stamp = $stamp
        Send-Review 'notes' @{}
    }
}

function Show-SelectedNote {
    if ($review.Editing) { return }
    $note = $NoteList.SelectedItem.Note
    $Decision.IsEnabled = $Jump.IsEnabled = $CompareNote.IsEnabled = [bool]$note
    if (!$note) {
        $NoteTitle.Text = 'No notes yet. M adds one.'
        $NoteBody.Text = ''
        return
    }
    $Decision.Content = if ($note.status -eq 'resolved') { 'reopen' } else { 'resolve' }
    $where = if ($note.revision -eq $state.Current) { 'original' }
        elseif ($note.suggestion) { "possible match F$($note.suggestion.frame) - verify" }
        else { 'original only - no unique match' }
    $NoteTitle.Text = "$($note.status)  /  $where"
    $NoteBody.Text = $note.text
    if ($note.reply) { $NoteBody.Text += [Environment]::NewLine + "agent > $($note.reply)" }
}

function Update-Notes($Rows) {
    $review.Notes = @($Rows | Where-Object { $_ })
    $ShowNotes.Content = "notes $($review.Notes.Count)"
    $selected = $NoteList.SelectedItem.Note.id
    $NoteList.Items.Clear()
    foreach ($row in $review.Notes) {
        $version = 0
        foreach ($item in $state.Items) { if ($item.id -eq $row.revision) { break }; $version++ }
        $label = "V$version  F$($row.frame)"
        if ($row.end_frame -ne $row.frame) { $label += "-$($row.end_frame)" }
        $label += "  $($row.status)  $($row.text)"
        $i = $NoteList.Items.Add([pscustomobject]@{Label=$label;Note=$row})
        if ($row.id -eq $selected) { $NoteList.SelectedIndex = $i }
    }
    if ($NoteList.SelectedIndex -lt 0) { $NoteList.SelectedIndex = $NoteList.Items.Count-1 }
    Show-SelectedNote
    Draw-Notes
}

function Close-Panel {
    if ($review.Saving) { return }
    $review.Editing = $false
    $ReviewPanel.Visibility = 'Collapsed'
    $Comment.Clear()
    $Versions.IsEnabled = $state.Items.Count -gt 0
    [void]$window.Focus()
}

function Show-Panel([bool]$Write) {
    if (!$review.Clock -or !$state.Ready -or $review.Editing) { return }
    $TrackAgent.IsChecked = $Follow.IsChecked = $false
    $review.Editing = $Write
    $ReviewPanel.Visibility = 'Visible'
    $controls = if ($Write) { 'Collapsed' } else { 'Visible' }
    $Decision.Visibility = $Jump.Visibility = $CompareNote.Visibility = $NoteList.Visibility = $controls
    $Editor.Visibility = if ($Write) { 'Visible' } else { 'Collapsed' }
    if ($Write) {
        $review.Revision = $state.Current
        $Versions.IsEnabled = $false
        $n = Get-CurrentFrame
        Set-ReviewFrame $n
        $review.First = $review.Last = $n
        if ($null -ne $review.In -and $null -ne $review.Out) {
            $review.First = $review.In; $review.Last = $review.Out
        }
        $NoteTitle.Text = "V$($Versions.SelectedIndex)  F$($review.First)-$($review.Last)"
        $NoteBody.Text = ''
        [void]$Comment.Focus()
    } else { Show-SelectedNote }
}

function Save-Comment {
    if (!$review.Editing -or $review.Saving) { return }
    if ([string]::IsNullOrWhiteSpace($Comment.Text)) {
        $NoteBody.Text = 'Enter a comment before saving.'
        return
    }
    if ($review.Revision -ne $state.Current) {
        $NoteBody.Text = 'Version changed. Recheck the spot.'
        return
    }
    $review.Saving = $true
    Send-Review 'add' @{frame=$review.First;end=$review.Last;text=$Comment.Text.Trim()}
}

function Move-Note([int]$Direction) {
    $current = Get-CurrentFrame
    $options = foreach ($note in $review.Notes) {
        $at = Get-NoteFrame $note
        if ($null -ne $at -and ($at-$current)*$Direction -gt 0) {
            [pscustomobject]@{Id=$note.id;At=$at;Distance=[math]::Abs($at-$current)}
        }
    }
    $target = $options | Sort-Object Distance | Select-Object -First 1
    if (!$target) { Show-Message 'No more notes this way. N lists all.'; return }
    Set-ReviewFrame $target.At
    Show-Panel $false
    $NoteList.SelectedItem = $NoteList.Items | Where-Object { $_.Note.id -eq $target.Id } | Select-Object -First 1
}

function Change-Revision($Index,$Seconds) {
    if ($Index -lt 0 -or $Index -ge $Versions.Items.Count) { return }
    if ($Index -eq $Versions.SelectedIndex) {
        Set-ReviewFrame (Get-FrameAt $Seconds)
        return
    }
    $review.JumpAt = $Seconds
    $review.Align = !$state.Playing
    $Versions.SelectedIndex = $Index
}

function Compare-Version([bool]$Original) {
    $i = $Versions.SelectedIndex
    if ($Versions.Items.Count -lt 2) { return }
    $to = if ($Original) { 0 } else { [math]::Max(0,$i-1) }
    if ($review.Pair -and $review.Pair[1] -eq $i -and ($review.Mode -eq $Original)) {
        $to = $review.Pair[0]
    } elseif ($i -eq 0) { $to = $Versions.Items.Count-1 }
    $review.Pair = @($i,$to)
    $review.Mode = $Original
    if ($to -ne $i -and $null -ne $review.In -and $null -ne $review.Out) {
        $review.Carry = @((Get-FrameTime $review.In),(Get-FrameTime $review.Out),$review.Loop)
    }
    Change-Revision $to (Get-Position)
}

function Open-LocalVideo($Path) {
    if ($review.Editing) { return }
    if ($state.Items.Count -and !$review.SkipConfirm) {
        $text = 'Open this video as a new V0? Current versions and their notes leave the list but stay on disk.'
        if ([Windows.MessageBox]::Show($window,$text,'ClipFlow','OKCancel','Question') -ne 'OK') { return }
    }
    if ($state.Ready) { Set-Playback $false }
    $review.Pair = $null
    $messages.Stop()
    $ReviewMessage.Text = 'Preparing video...'  # Stays until the import answers.
    $Follow.IsChecked = $true
    $TrackAgent.IsChecked = $false
    Send-Review 'open' @{path=$Path}
}

function Invoke-ReviewKey($Event) {
    $key = if ($Event.Key -eq 'System') { $Event.SystemKey } else { $Event.Key }
    # Test events may carry Modifiers; real key events read the keyboard.
    $mods = if ($Event.PSObject.Properties['Modifiers']) { $Event.Modifiers } else { [Windows.Input.Keyboard]::Modifiers }
    $Event.Handled = $true
    if ($key -eq 'Escape' -and $Help.IsVisible) { Switch-Help; return $true }
    if ($mods -eq 'Control' -and $key -eq 'P') {
        if ($Projects.IsVisible) { Hide-Projects } else { Show-Projects }
        return $true
    }
    if ($mods -eq 'Control' -and $key -eq 'OemComma') {
        if ($SettingsView.IsVisible) { Hide-Settings } else { Show-Settings }
        return $true
    }
    if ($SettingsView.IsVisible) {
        if ($key -eq 'Escape') { Hide-Settings; return $true }
        if ($key -eq 'Return') { Save-Setting $SettingValue.Text; return $true }
        $Event.Handled = $false
        return $true
    }
    if ($Projects.IsVisible) {
        if ($key -eq 'Escape') { Hide-Projects; return $true }
        if ($key -eq 'Return') { Open-Project; return $true }
        $Event.Handled = $false  # Lists and the filter keep their own keys.
        return $true
    }
    if ($key -eq 'Escape') {
        if ($ReviewPanel.IsVisible) { Close-Panel } else { Clear-Range; Draw-Notes }
        return $true
    }
    if ($review.Editing) {
        if ($key -eq 'Return') { Save-Comment } else { $Event.Handled = $false }
        return $true
    }
    if ($key -eq 'Return') { return $true }
    if ($key -in 'F1','H','OemQuestion') { if (!$Event.IsRepeat) { Switch-Help }; return $true }  # Never re-click a focused resolve button.
    if ($mods -eq 'Control' -and $key -eq 'O') { Open-Dialog; return $true }
    if (!$state.Ready -or !$review.Clock) { $Event.Handled = $false; return $false }
    $n = Get-CurrentFrame
    switch ($key.ToString()) {
        'Left' {}
        'Right' {}
        'End' { Set-ReviewFrame ($review.Clock.count-1); return $true }
        'Up' { Move-Note -1; return $true }
        'Down' { Move-Note 1; return $true }
        'M' { Show-Panel $true; return $true }
        'N' { if ($ReviewPanel.IsVisible) { Close-Panel } else { Show-Panel $false }; return $true }
        'L' { Switch-Loop; return $true }
        'OemOpenBrackets' { Set-Range 'In'; return $true }
        'Oem4' { Set-Range 'In'; return $true }
        'OemCloseBrackets' { Set-Range 'Out'; return $true }
        'Oem6' { Set-Range 'Out'; return $true }
        'Tab' { if (!$Event.IsRepeat) { Compare-Version ($mods -eq 'Shift') }; return $true }
        default { $Event.Handled = $false; return $false }
    }
    $sign = if ($key -eq 'Right') { 1 } else { -1 }
    if ($mods -eq 'Alt') {
        $cuts = @($review.Clock.cuts | Where-Object { ($_-$n)*$sign -gt 0 })
        if (!$cuts.Count) { Show-Message 'No more known cuts.'; return $true }
        $n = if ($sign -gt 0) { $cuts[0] } else { $cuts[-1] }
    } elseif ($mods -eq 'Control') {
        $n = Get-FrameAt ((Get-Position)+$sign)
    } elseif ($mods -eq 'Shift') { $n += 10*$sign }
    else { $n += $sign }
    Set-ReviewFrame $n
    return $true
}

function Open-Dialog {
    if ($review.Editing) { return }
    $picker = [Microsoft.Win32.OpenFileDialog]::new()
    $picker.Filter = 'Video|*.mp4;*.m4v;*.mov;*.mkv;*.webm;*.avi'
    if ($picker.ShowDialog($window)) { Open-LocalVideo $picker.FileName }
}

function Receive-Review($Request,$Result) {
    if ($Request.action -eq 'projects') {
        if ($Result.error) { $Requirements.Text = $Result.error; return }
        $review.Projects = @($Result.projects)
        $missing = @($Result.requirements | Where-Object { !$_.ok })
        $Requirements.Text = if ($missing.Count) {
            ($missing | ForEach-Object { "$($_.name): $($_.fix)" }) -join [Environment]::NewLine
        } else { 'Player ready: ' + (($Result.requirements | ForEach-Object { $_.name }) -join ', ') + ' found.' }
        Fill-Projects
        return
    }
    if ($Request.action -in 'settings','setting') {
        if ($Result.error) {
            $SettingMessage.Text = $Result.error
            if ($Request.action -eq 'settings') { $SettingsSystem.Text = '' }
            return
        }
        Fill-Settings $Result
        if ($Result.saved) { $SettingMessage.Text = 'Saved. New ClipFlow commands use it now; restart the agent to apply.' }
        return
    }
    if ($Request.action -eq 'switch') {
        if ($Result.error) { $Requirements.Text = $Result.error; return }
        $script:SessionPath = $Result.session
        Hide-Projects
        Reset-Player
        Show-Message "Opened $($Result.name)"
        return
    }
    if ($Request.action -eq 'add') { $review.Saving = $false }
    if ($Request.action -eq 'open') {
        Show-Message $(if ($Result.error) { $Result.error } else { "Opened $($Result.opened)" })
        if (!$Result.error) { Select-Latest }
        return
    }
    if ($Request.revision -ne $state.Current) { return }
    if ($Request.action -eq 'frame') {
        $path = Join-Path $review.Temp "$($Request.seq).png"
        if ($Request.seq -eq $review.FrameSeq) {
            $review.FrameSeq = 0
            if ($review.Queued) {
                $review.Queued = $false
                Set-ReviewFrame $review.Index
            } elseif (!$Result.error) {
                $bmp = [Windows.Media.Imaging.BitmapImage]::new()
                $bmp.BeginInit()
                $bmp.CacheOption = 'OnLoad'
                $bmp.StreamSource = [IO.MemoryStream]::new([IO.File]::ReadAllBytes($path))
                $bmp.EndInit()
                $bmp.Freeze()
                $Still.Source = $bmp
                $Still.Visibility = 'Visible'
            }
        }
        if ([IO.File]::Exists($path)) { [IO.File]::Delete($path) }
    }
    if ($Result.error) {
        Show-Message $Result.error
        if ($Request.action -eq 'frame') { Hide-Still }
        if ($Request.action -eq 'load') { $review.Carry = $null }
        return
    }
    if ($Request.action -eq 'frame') { return }
    if ($Request.action -eq 'load') {
        $review.Clock = $Result
        $Mark.IsEnabled = $Loop.IsEnabled = $true
        if ($review.Carry) {
            $first,$last,$looping = $review.Carry
            $review.Carry = $null
            $review.In = Get-FrameAt $first
            $review.Out = Get-FrameAt $last
            Show-Message "IN F$($review.In)  OUT F$($review.Out)"
            if ($looping) { $review.Loop = $true; $Loop.Content = 'looping'; $loops.Start() }
        }
        if ($review.CompareId) {
            $match = $Result.notes | Where-Object { $_.id -eq $review.CompareId } | Select-Object -First 1
            $review.CompareId = $null
            if ($match.suggestion) {
                $state.At = Get-FrameTime $match.suggestion.frame
                Show-Message 'Possible match. Verify the shot.'
            } else {
                Show-Message 'Same time only. No clear match.'
            }
        }
        Sync-PausedFrame
    }
    if ($Request.action -eq 'add') {
        Close-Panel
        Show-Message 'Saved. The agent reads it at its next review.'
    }
    Update-Notes $Result.notes
}

$responses.add_Tick({
    foreach ($seq in @($review.Pending.Keys | Sort-Object)) {
        $request = $review.Pending[$seq]
        $path = Join-Path $review.Temp "$seq.json"
        try {
            if ([IO.File]::Exists($path)) {
                $result = ConvertFrom-Json -InputObject ([IO.File]::ReadAllText($path))
                [IO.File]::Delete($path)
            } else {
                # Imports run beside navigation. Other answers keep their order.
                $limit = if ($request.action -eq 'open') { 1800 } else { 60 }
                if (([DateTime]::UtcNow - $review.Sent[$seq]).TotalSeconds -lt $limit) {
                    if ($request.action -eq 'open') { continue } else { break }
                }
                $result = [pscustomobject]@{error='ClipFlow did not answer. Try again.'}
            }
        } catch { $result = [pscustomobject]@{error='Could not read the ClipFlow answer.'} }
        $review.Pending.Remove($seq)
        $review.Sent.Remove($seq)
        try { Receive-Review $request $result }
        catch {
            $review.Saving = $false
            if ($request.action -eq 'frame') { Hide-Still }
            Show-Message "Review update failed: $($_.Exception.Message)"
        }
    }
    if (!$review.Pending.Count) { $responses.Stop() }
})
$loops = [Windows.Threading.DispatcherTimer]::new()
$loops.Interval = [TimeSpan]::FromMilliseconds(15)
$loops.add_Tick({
    if ($review.Loop -and $state.Playing -and $review.Clock -and (Get-CurrentFrame) -gt $review.Out) { Restart-Loop }
})
$window.add_Closed({ $loops.Stop(); $responses.Stop(); $messages.Stop() })
$Rail.add_SizeChanged({ Draw-Notes })
$OpenFile.add_Click({ Open-Dialog })
$ShowHelp.add_Click({ Switch-Help })
$ShowProjects.add_Click({ if ($Projects.IsVisible) { Hide-Projects } else { Show-Projects } })
$ProjectFilter.add_TextChanged({ Fill-Projects })
$ShowSettings.add_Click({ if ($SettingsView.IsVisible) { Hide-Settings } else { Show-Settings } })
$SettingList.add_SelectionChanged({ $SettingMessage.Text = ''; Show-Setting })
$SaveSetting.add_Click({ Save-Setting $SettingValue.Text })
$ClearSetting.add_Click({ Save-Setting '' })
$BrowseSetting.add_Click({ Find-Setting })
$ProjectAll.add_Click({ Fill-Projects })
$ProjectList.add_SelectionChanged({ Fill-Sessions })
$ProjectList.add_MouseDoubleClick({ Open-Project })
$SessionList.add_MouseDoubleClick({ Open-Project })
$window.add_Drop({
    param($sender,$e)
    if ($e.Data.GetDataPresent([Windows.DataFormats]::FileDrop)) {
        Open-LocalVideo ($e.Data.GetData([Windows.DataFormats]::FileDrop)[0])
    }
})
$Mark.add_Click({ Show-Panel $true })
$Loop.add_Click({ Switch-Loop })
$ShowNotes.add_Click({ if ($ReviewPanel.IsVisible) { Close-Panel } else { Show-Panel $false } })
$Dismiss.add_Click({ Close-Panel })
$SaveNote.add_Click({ Save-Comment })
$NoteList.add_SelectionChanged({ Show-SelectedNote })
$Decision.add_Click({
    $note = $NoteList.SelectedItem.Note
    if ($note) {
        $status = if ($note.status -eq 'resolved') { 'pending' } else { 'resolved' }
        Send-Review 'decision' @{id=$note.id;version=$note.version;status=$status}
    }
})
$Jump.add_Click({
    $note = $NoteList.SelectedItem.Note
    for ($i=0;$i -lt $state.Items.Count;$i++) {
        if ($state.Items[$i].id -eq $note.revision) {
            Set-Playback $false
            Change-Revision $i $note.seconds
            break
        }
    }
})
$CompareNote.add_Click({
    $note = $NoteList.SelectedItem.Note
    if (!$note) { return }
    Set-Playback $false
    if ($note.revision -eq $state.Current -and $Versions.SelectedIndex -eq $state.Items.Count-1) {
        Show-Message 'Already on the latest version.'
    } elseif ($note.revision -eq $state.Current) {
        $review.CompareId = $note.id
        Change-Revision ($state.Items.Count-1) $note.seconds
    } elseif ($note.suggestion) { Set-ReviewFrame $note.suggestion.frame }
    else { Show-Message 'No clear match. Open the original.' }
})
