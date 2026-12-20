# The parent reads JSON from stdout after the window handshake. Only this UI can open an editor.
foreach ($name in 'ShowNotes','Still','ReviewPanel','Dismiss','Decision','Jump','CompareNote','NoteList','NoteTitle','NoteBody','Editor','SaveNote','Comment','ReviewMessage','Ticks','Mark','Loop','Help','HelpText','ShowHelp','Projects','ProjectAll','ProjectFilter','Requirements','ProjectList','SessionList','ShowProjects','ShowSettings','SettingsView','SettingsFile','SettingsSystem','SettingList','SettingTitle','SettingHelp','SettingValue','BrowseSetting','SaveSetting','ClearSetting','SettingSource','SettingMessage','SettingsSummary','SettingKey','SettingState','Art','SessionHint','ShowLibrary','LibraryView','LibraryFilter','LibraryTabs','LibraryAbout','LibraryCount','LibraryList','LibraryPlaceholder','LibraryImage','LibraryTitle','LibraryMeta','LibraryDetail','LibraryPath','PlaySound','RevealItem') {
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
  Ctrl+L         library: effects, transitions, sounds, overlays, sources, scenes
  Ctrl+T         keep the player on top of other windows (again to release)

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
    Hide-Library
    $Projects.Visibility = 'Visible'
    $Requirements.Text = 'Reading projects...'
    Send-Review 'projects' @{}
    [void]$ProjectFilter.Focus()
}

function Show-Settings {
    if ($review.Editing) { return }
    if ($state.Ready) { Set-Playback $false }
    $Help.Visibility = $Projects.Visibility = 'Collapsed'
    Hide-Library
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

$artwork = @{  # Not $art: PowerShell names ignore case and $Art is the canvas.
    CLIPFLOW_DATA_DIR = @(
        @{d='M12,12 h32 l6,7 h58 v33 h-96 z'; fill='#22292C'; stroke='#68E09F'},
        @{d='M26,28 h18 v14 h-18 z M51,28 h18 v14 h-18 z M76,28 h18 v14 h-18 z'; fill='#3A4448'},
        @{text='models  cache  library'; x=24; y=44; size=5; color='#A6B0B4'})
    CLIPFLOW_LIBRARY_DIR = @(
        @{d='M8,14 h104 v32 h-104 z'; fill='#1B2023'},
        @{d='M12,16 h4 v3 h-4 z M24,16 h4 v3 h-4 z M36,16 h4 v3 h-4 z M48,16 h4 v3 h-4 z M60,16 h4 v3 h-4 z M72,16 h4 v3 h-4 z M84,16 h4 v3 h-4 z M96,16 h4 v3 h-4 z M12,41 h4 v3 h-4 z M24,41 h4 v3 h-4 z M36,41 h4 v3 h-4 z M48,41 h4 v3 h-4 z M60,41 h4 v3 h-4 z M72,41 h4 v3 h-4 z M84,41 h4 v3 h-4 z M96,41 h4 v3 h-4 z'; fill='#464D50'},
        @{d='M14,22 h26 v16 h-26 z'; fill='#9FCBFA'}, @{d='M46,22 h26 v16 h-26 z'; fill='#68E09F'}, @{d='M78,22 h26 v16 h-26 z'; fill='#FFC172'},
        @{d='M84,30 l6,6 l10,-12'; stroke='#0C0D0F'; width=2.5})
    CLIPFLOW_CACHE_DIR = @(
        @{d='M66,4 L38,34 h17 l-6,22 l30,-32 h-17 z'; fill='#FFC172'},
        @{d='M14,30 h16 M18,22 h12 M18,38 h12 M90,30 h16 M90,22 h12 M90,38 h12'; stroke='#464D50'; width=2})
    CLIPFLOW_MODELS_DIR = @(
        @{d='M42,12 h36 v36 h-36 z'; fill='#22292C'; stroke='#68E09F'},
        @{d='M48,6 v6 M56,6 v6 M64,6 v6 M72,6 v6 M48,48 v6 M56,48 v6 M64,48 v6 M72,48 v6 M36,18 h6 M36,26 h6 M36,34 h6 M36,42 h6 M78,18 h6 M78,26 h6 M78,34 h6 M78,42 h6'; stroke='#68E09F'; width=1.5},
        @{text='AI'; x=52; y=21; size=13; color='#68E09F'})
    CLIPFLOW_CLAP_DIR = @(
        @{d='M6,30 l6,-8 l6,16 l6,-24 l6,30 l6,-18 l6,8 l6,-6 l6,4 l6,-2'; stroke='#68E09F'; width=2},
        @{d='M76,26 a13,13 0 1 0 26,0 a13,13 0 1 0 -26,0'; stroke='#FFC172'; width=2.5},
        @{d='M99,36 l12,12'; stroke='#FFC172'; width=3.5},
        @{text='"punch"'; x=8; y=46; size=7; color='#A6B0B4'})
    CLIPFLOW_SAM_DIR = @(
        @{d='M8,6 h104 v48 h-104 z'; fill='#1B2023'},
        @{d='M14,48 l14,-18 l10,10 l12,-16 l14,24 z'; fill='#2C3438'},
        @{d='M52,20 a8,8 0 1 0 16,0 a8,8 0 1 0 -16,0 M44,54 q16,-30 32,0 z'; fill='#68E09F'},
        @{d='M49,20 a11,11 0 1 0 22,0 a11,11 0 1 0 -22,0 M40,54 q20,-36 40,0'; stroke='#FFC172'; width=1.2; dash=$true})
    CLIPFLOW_BANDIT_DIR = @(
        @{d='M8,14 l5,-5 l5,10 l5,-8 l5,6 l5,-4 l5,6 l5,-7 l5,5 l5,-3 l5,3'; stroke='#9FCBFA'; width=2},
        @{d='M8,32 q6,-8 12,0 t12,0 t12,0 t12,0 t12,0'; stroke='#68E09F'; width=2},
        @{d='M8,48 h10 l3,-8 l3,14 l3,-6 h20 l3,-10 l3,12 h10'; stroke='#FFC172'; width=2},
        @{text='voice'; x=82; y=8; size=7; color='#9FCBFA'}, @{text='music'; x=82; y=26; size=7; color='#68E09F'},
        @{text='effects'; x=82; y=43; size=7; color='#FFC172'})
    CLIPFLOW_VFI_DIR = @(
        @{d='M8,10 h30 v40 h-30 z M82,10 h30 v40 h-30 z'; fill='#1B2023'; stroke='#464D50'},
        @{d='M45,10 h30 v40 h-30 z'; fill='#1B2023'; stroke='#68E09F'; dash=$true},
        @{d='M17,40 a6,6 0 1 0 12,0 a6,6 0 1 0 -12,0 M91,20 a6,6 0 1 0 12,0 a6,6 0 1 0 -12,0'; fill='#9FCBFA'},
        @{d='M54,30 a6,6 0 1 0 12,0 a6,6 0 1 0 -12,0'; fill='#68E09F'},
        @{text='new'; x=52; y=51; size=6; color='#68E09F'})
    CLIPFLOW_BLENDER_EXE = @(
        @{d='M14,46 l18,-30 h60 l-18,30 z'; fill='#1D2326'; stroke='#464D50'},
        @{d='M30,48 l14,-24 h20 l-14,24 z'; fill='#68E09F'},
        @{text='TITLE'; x=52; y=24; size=11; color='#FFC172'},
        @{d='M56,54 l14,-24 h20 l-14,24 z'; fill='#9FCBFA'})
    CLIPFLOW_NODE_EXE = @(
        @{d='M60,6 l22,12 v24 l-22,12 l-22,-12 v-24 z'; fill='#1B2023'; stroke='#68E09F'; width=2},
        @{text='JS'; x=51; y=21; size=13; color='#68E09F'})
    CLIPFLOW_HYPERFRAMES_CLI = @(
        @{d='M10,22 h18 M6,30 h22 M12,38 h16'; stroke='#464D50'; width=2},
        @{text='Aa'; x=36; y=8; size=34; color='#FFC172'},
        @{d='M92,14 l8,8 M96,40 l10,-4'; stroke='#68E09F'; width=2})
    CLIPFLOW_CAPCUT_BUILDER = @(
        @{d='M8,12 h44 v9 h-44 z M56,12 h30 v9 h-30 z'; fill='#9FCBFA'},
        @{d='M8,26 h28 v9 h-28 z M40,26 h56 v9 h-56 z'; fill='#68E09F'},
        @{d='M20,40 h60 v9 h-60 z'; fill='#FFC172'},
        @{d='M64,6 v50'; stroke='#FF9678'; width=1.5})
    CLIPFLOW_SFX_CONFIG = @(
        @{d='M18,24 h12 l14,-12 v36 l-14,-12 h-12 z'; fill='#68E09F'},
        @{d='M52,20 q8,10 0,20 M60,14 q14,16 0,32 M68,8 q20,22 0,44'; stroke='#9FCBFA'; width=2},
        @{text='local  online'; x=78; y=26; size=6; color='#A6B0B4'})
    CLIPFLOW_SAM_CACHE = @(
        @{d='M22,14 h40 v36 h-40 z'; fill='#1B2023'; stroke='#464D50'},
        @{d='M30,8 h40 v36 h-40 z'; fill='#1B2023'; stroke='#68E09F'},
        @{d='M44,20 a6,6 0 1 0 12,0 a6,6 0 1 0 -12,0 M38,44 q12,-22 24,0 z'; fill='#68E09F'},
        @{d='M80,30 l8,8 l18,-20'; stroke='#68E09F'; width=3})
}

function Draw-Art($Key) {
    $Art.Children.Clear()
    foreach ($shape in @($artwork[$Key])) {
        if (!$shape) { continue }
        if ($shape.text) {
            $label = [Windows.Controls.TextBlock]::new()
            $label.Text = $shape.text
            $label.FontSize = $shape.size
            $label.Foreground = $shape.color
            [Windows.Controls.Canvas]::SetLeft($label,$shape.x)
            [Windows.Controls.Canvas]::SetTop($label,$shape.y)
            [void]$Art.Children.Add($label)
            continue
        }
        $path = [Windows.Shapes.Path]::new()
        $path.Data = [Windows.Media.Geometry]::Parse($shape.d)
        if ($shape.fill) { $path.Fill = $shape.fill }
        if ($shape.stroke) {
            $path.Stroke = $shape.stroke
            $path.StrokeThickness = if ($shape.width) { $shape.width } else { 1.5 }
            $path.StrokeLineJoin = 'Round'
            $path.StrokeStartLineCap = $path.StrokeEndLineCap = 'Round'
        }
        if ($shape.dash) { $path.StrokeDashArray = [Windows.Media.DoubleCollection]::Parse('3 2') }
        [void]$Art.Children.Add($path)
    }
}

function Get-StateText($Row) {
    switch ($Row.state) {
        'ready' { if ($Row.kind -eq 'flag') { 'on' } else { 'found' } }
        'missing' { 'missing' }
        'builtin' { 'built-in' }
        default { if ($Row.kind -eq 'flag') { 'off' } else { 'not set' } }
    }
}

function Fill-Settings($Result) {
    $key = $SettingList.SelectedItem.Row.key
    if ($Result.saved) { $key = $Result.saved }
    $SettingsFile.Text = "Saved in $($Result.file). Your terminal and the agent's own config still take priority."
    $SettingList.Items.Clear()
    $group = ''
    $counts = @{ ready=0; missing=0; off=0; builtin=0 }
    foreach ($row in @($Result.settings)) {
        if (!$row) { continue }
        $counts[$row.state]++
        if ($row.group -ne $group) {
            $group = $row.group
            [void]$SettingList.Items.Add([pscustomobject]@{Header=$group.ToUpper();HeaderVis='Visible';RowVis='Collapsed';Selectable=$false;Row=$null})
        }
        $where = if ($row.state -eq 'builtin') { 'works without setup' }
            elseif ($row.where) { $row.where } else { 'not configured' }
        if ($row.agent -and $row.agent -ne $row.value) { $where = "agent: $($row.agent)" }
        $item = [pscustomobject]@{Header='';HeaderVis='Collapsed';RowVis='Visible';Selectable=$true;Row=$row
            Label=$row.label; Where=$where; Dot=$palette[$row.state]; StateText=(Get-StateText $row)}
        $i = $SettingList.Items.Add($item)
        if ($row.key -eq $key) { $SettingList.SelectedIndex = $i }
    }
    if ($SettingList.SelectedIndex -lt 0) { $SettingList.SelectedIndex = 1 }
    $parts = @("$($counts.ready) found")
    if ($counts.missing) { $parts += "$($counts.missing) missing" }
    if ($counts.off) { $parts += "$($counts.off) not set" }
    if ($counts.builtin) { $parts += "$($counts.builtin) built-in" }
    $SettingsSummary.Text = $parts -join '   '
    $lines = @()
    $spaces = @($Result.workspaces.PSObject.Properties)
    $lines += if ($spaces.Count) { 'Workspaces: ' + (($spaces | ForEach-Object { "$($_.Name) = $($_.Value)" }) -join ';  ') }
        else { 'Workspaces: none registered yet (clipflow workspace add NAME PATH).' }
    $missing = @($Result.requirements | Where-Object { !$_.ok })
    $lines += if ($missing.Count) { $missing | ForEach-Object { "Player: $($_.name) missing. $($_.fix)" } }
        else { 'Player: ' + (($Result.requirements | ForEach-Object { $_.name }) -join ', ') + ' found.' }
    $SettingsSystem.Text = Join-Lines $lines
    Show-Setting
}

function Show-Setting {
    $item = $SettingList.SelectedItem
    if ($item -and !$item.Selectable) {
        # Group headers are labels only.
        $SettingList.SelectedIndex = [math]::Min($SettingList.SelectedIndex + 1, $SettingList.Items.Count - 1)
        return
    }
    $row = $item.Row
    $BrowseSetting.IsEnabled = $SaveSetting.IsEnabled = $ClearSetting.IsEnabled = [bool]$row
    if (!$row) { return }
    Draw-Art $row.key
    $SettingTitle.Text = $row.label
    $SettingKey.Text = $row.key
    $SettingHelp.Text = $row.purpose
    $SettingValue.Text = $row.value
    $BrowseSetting.Visibility = if ($row.kind -eq 'flag') { 'Collapsed' } else { 'Visible' }
    $SettingState.Foreground = $palette[$row.state]
    $SettingState.Text = switch ($row.state) {
        'ready' { if ($row.kind -eq 'flag') { 'On.' } else { "Found: $($row.where)" } }
        'missing' { "Missing. ClipFlow looks in $($row.where)`n$($row.impact)" }
        'builtin' { "Works without setup. $($row.impact)" }
        default { if ($row.kind -eq 'flag') { 'Off.' } else { "Not set. $($row.impact)" } }
    }
    $notes = @()
    if ($row.agent) {
        $found = if ($row.agent_state -eq 'ready') { 'found' } else { 'not found' }
        $notes += "The Codex agent uses its own value ($found): $($row.agent)"
    }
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

$library = @{ Category='effects'; Loaded=$false; Counts=@(); Key=$null; Path=$null; Player=$null }
$glyphs = @{ sources=@('>','#9FCBFA'); effects=@('*','#68E09F'); transitions=@('|>','#68E09F'); overlays=@('[]','#FFC172')
    sounds=@('~','#9FCBFA'); recipe=@('~~','#FFC172'); hyperframes=@('Aa','#FFC172'); blender=@('3D','#9FCBFA') }
$libraryInput = [Windows.Threading.DispatcherTimer]::new()
$libraryInput.Interval = [TimeSpan]::FromMilliseconds(250)
$libraryInput.add_Tick({ $libraryInput.Stop(); Request-Library $false })

function Request-Library([bool]$Refresh) {
    $LibraryCount.Text = 'Reading...'
    Send-Review 'library' @{category=$library.Category;query=$LibraryFilter.Text.Trim();refresh=$Refresh}
}

function Show-Library {
    if ($review.Editing) { return }
    if ($state.Ready) { Set-Playback $false }
    $Help.Visibility = $Projects.Visibility = $SettingsView.Visibility = 'Collapsed'
    $LibraryView.Visibility = 'Visible'
    Request-Library $true
    [void]$LibraryFilter.Focus()
}

function Stop-Sound {
    if ($library.Player) { $library.Player.Stop(); $library.Player.Close() }
    $PlaySound.Content = 'play'
}

function Hide-Library {
    if (!$LibraryView.IsVisible) { return }
    Stop-Sound
    $LibraryView.Visibility = 'Collapsed'
    [void]$window.Focus()
}

function Fill-LibraryTabs {
    $LibraryTabs.Children.Clear()
    foreach ($tab in @($library.Counts)) {
        if (!$tab) { continue }
        $count = if ($null -eq $tab.count) { '?' } else { $tab.count }
        $button = [Windows.Controls.Button]::new()
        $button.Content = "$($tab.label) $count"
        $button.Tag = $tab.id
        $button.ToolTip = $tab.about
        $button.Foreground = if ($tab.id -eq $library.Category) { '#68E09F' } else { '#A6B0B4' }
        if ($tab.id -eq $library.Category) { $button.BorderBrush = '#68E09F'; $button.BorderThickness = [Windows.Thickness]::new(0,0,0,2) }
        $button.add_Click({ param($sender) Select-LibrarySection $sender.Tag })
        [void]$LibraryTabs.Children.Add($button)
    }
}

function Select-LibrarySection($Id) {
    if ($Id -eq $library.Category) { return }
    $library.Category = $Id
    $LibraryFilter.Text = ''
    Fill-LibraryTabs
    Request-Library $false
}

function Fill-Library($Result) {
    if ($Result.counts) { $library.Counts = @($Result.counts) }
    Fill-LibraryTabs
    $LibraryAbout.Text = $Result.about
    $LibraryList.Items.Clear()
    foreach ($item in @($Result.items)) {
        if (!$item) { continue }
        $glyph = $glyphs[$(if ($item.kind -eq 'recipe') { 'recipe' } else { $library.Category })]
        [void]$LibraryList.Items.Add([pscustomobject]@{Item=$item; Title=$item.title; Meta=$item.meta
            Thumb = if ($item.thumb) { $item.thumb } else { $null }
            Glyph=$glyph[0]; GlyphColor=$glyph[1]; Flag = if ($item.missing) { 'file moved' } else { '' }})
    }
    $shown = $LibraryList.Items.Count
    $LibraryCount.Text = if ($Result.empty) { $Result.empty }
        elseif ($Result.total -gt $shown) { "Showing $shown of $($Result.total). Type to narrow the list." }
        else { Format-Count $Result.total "item" }
    if ($shown) { $LibraryList.SelectedIndex = 0 } else { Clear-LibraryItem }
}

function Clear-LibraryItem {
    Stop-Sound
    $library.Key = $library.Path = $null
    $LibraryImage.Source = $null
    $LibraryPlaceholder.Text = ''
    $LibraryTitle.Text = $LibraryMeta.Text = $LibraryDetail.Text = $LibraryPath.Text = ''
    $PlaySound.Visibility = 'Collapsed'
    $RevealItem.IsEnabled = $false
}

function Request-LibraryItem {
    $item = $LibraryList.SelectedItem.Item
    if (!$item) { return }
    Stop-Sound
    $library.Key = $item.key
    $library.Path = $item.path
    $LibraryTitle.Text = $item.title
    $LibraryMeta.Text = $item.meta
    $LibraryDetail.Text = ''
    $LibraryPath.Text = $item.path
    $LibraryImage.Source = $null
    $LibraryPlaceholder.Text = 'Rendering preview...'
    $PlaySound.Visibility = 'Collapsed'
    $RevealItem.IsEnabled = [bool]$item.path
    Send-Review 'library_item' @{category=$library.Category;key=$item.key}
}

function Show-LibraryItem($Result) {
    if ($Result.key -ne $library.Key) { return }  # The selection moved on.
    if ($Result.image -and [IO.File]::Exists($Result.image)) {
        $bmp = [Windows.Media.Imaging.BitmapImage]::new()
        $bmp.BeginInit()
        $bmp.CacheOption = 'OnLoad'
        $bmp.StreamSource = [IO.MemoryStream]::new([IO.File]::ReadAllBytes($Result.image))
        $bmp.EndInit()
        $bmp.Freeze()
        $LibraryImage.Source = $bmp
        $LibraryPlaceholder.Text = ''
    } else {
        $LibraryPlaceholder.Text = switch ($Result.kind) { 'recipe' { 'Layered sound recipe' } 'subtitle' { 'Subtitle style (.ass)' } default { 'No preview' } }
    }
    $lines = @()
    if ($Result.description) { $lines += $Result.description }
    if ($Result.tags) { $lines += 'Tags: ' + (@($Result.tags) -join ', ') }
    if ($Result.problem) { $lines += $Result.problem }
    if ($Result.kind -eq 'python') {
        if ($Result.media) {
            $library.Path = $Result.media
            $LibraryPath.Text = $Result.media
            $RevealItem.IsEnabled = $true
            $lines += 'Saved demo frame. Open the Qt player to play the preview.'
        }
    } elseif ($library.Category -eq 'effects') { $lines += 'Left: the plain frame. Right: with this effect.' }
    if ($library.Category -eq 'transitions') { $lines += 'Left: outgoing shot. Right: the transition at its strongest frame.' }
    if ($Result.layers) { $lines += 'Layers: ' + (@($Result.layers) -join ', ') }
    if ($Result.missing) { $lines += 'The file is no longer at this path. Analysis results are kept.' }
    $LibraryDetail.Text = Join-Lines $lines
    $PlaySound.Visibility = if ($Result.playable) { 'Visible' } else { 'Collapsed' }
}

function Switch-Sound {
    if ($PlaySound.Content -eq 'stop') { Stop-Sound; return }
    if (!$library.Path) { return }
    if (!$library.Player) {
        $library.Player = [Windows.Media.MediaPlayer]::new()
        $library.Player.add_MediaEnded({ $PlaySound.Content = 'play' })
    }
    $library.Player.Open([Uri]::new($library.Path))
    $library.Player.Play()
    $PlaySound.Content = 'stop'
}

function Hide-Projects {
    $Projects.Visibility = 'Collapsed'
    [void]$window.Focus()
}

$palette = @{ ready='#68E09F'; missing='#FF9678'; off='#70787B'; builtin='#9FCBFA' }

function Format-Ago($Seconds) {
    $minutes = [int](([DateTimeOffset]::UtcNow.ToUnixTimeSeconds() - [double]$Seconds) / 60)
    if ($minutes -lt 1) { return 'agent now' }
    return "agent $($minutes)m ago"
}

function Format-Count([int]$Count,[string]$Word) {
    if ($Count -eq 1) { return "1 $Word" }
    return "$Count $($Word)s"
}

function Fill-Projects {
    $selected = $ProjectList.SelectedItem.Row.live
    $ProjectList.Items.Clear()
    $text = $ProjectFilter.Text.Trim()
    $shown = 0
    foreach ($row in @($review.Projects)) {
        if (!$row) { continue }
        if ($row.hidden -and !$ProjectAll.IsChecked -and !$row.current) { continue }
        if ($text -and $row.name -notlike "*$text*") { continue }
        $notes = [int]$row.open_notes
        $kind = switch ($row.kind) { 'live' { 'live history' } 'previews' { 'previews only' } default { 'unreadable' } }
        $recent = $row.agent -and ([DateTimeOffset]::UtcNow.ToUnixTimeSeconds() - $row.agent) -lt 3600
        $card = [pscustomobject]@{
            Row=$row; Name=$row.name; When=(Format-Stamp $row.modified); Kind=$kind
            Versions = Format-Count $row.versions $(if ($row.kind -eq 'previews') { 'preview' } else { 'version' })
            Notes = if ($notes -eq 1) { '1 open note' } else { "$notes open notes" }
            NotesVis = if ($notes -gt 0) { 'Visible' } else { 'Collapsed' }
            Agent = if ($recent) { Format-Ago $row.agent } else { '' }
            AgentVis = if ($recent) { 'Visible' } else { 'Collapsed' }
            Current='open now'; CurrentVis = if ($row.current) { 'Visible' } else { 'Collapsed' }
            Accent = if ($row.current) { '#68E09F' } elseif ($notes -gt 0) { '#FFC172' } else { '#23292C' }
            Fade = if ($row.hidden) { 0.6 } else { 1.0 }
            Thumb = if ($row.thumb) { $row.thumb } else { $null }
            Placeholder = if ($row.thumb) { '' } else { 'no preview' }
        }
        $i = $ProjectList.Items.Add($card)
        $shown++
        if ($row.live -eq $selected -or (!$selected -and $row.current)) { $ProjectList.SelectedIndex = $i }
    }
    if ($ProjectList.SelectedIndex -lt 0 -and $ProjectList.Items.Count) { $ProjectList.SelectedIndex = 0 }
    if (!$shown) { $SessionHint.Text = 'No project matches the filter.' }
    Fill-Sessions
}

function Fill-Sessions {
    $SessionList.Items.Clear()
    $row = $ProjectList.SelectedItem.Row
    if (!$row) { return }
    if ($row.kind -eq 'previews') {
        $SessionHint.Text = 'Opening this project turns its finished previews into versions you can review.'
        return
    }
    $rows = @($row.session_rows | Where-Object { $_ })
    $SessionHint.Text = if ($rows.Count -gt 1) { 'Each agent run or opened video starts a session. Pick one to bring it back.' }
        else { 'One session so far. A new agent run or opened video adds another here.' }
    foreach ($item in $rows) {
        $meta = '{0}   {1}' -f (Format-Stamp $item.started),(Format-Count $item.versions 'version')
        if ($item.active) { $meta += '   current' }
        $card = [pscustomobject]@{Title=$item.title;Meta=$meta;Id=$item.id;Active=$item.active
            Accent = if ($item.active) { '#68E09F' } else { '#23292C' }}
        $i = $SessionList.Items.Add($card)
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
    $ShowNotes.Opacity = if ($review.Notes.Count) { 1 } else { 0.45 }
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
    if ($mods -eq 'Control' -and $key -eq 'L') {
        if ($LibraryView.IsVisible) { Hide-Library } else { Show-Library }
        return $true
    }
    if ($LibraryView.IsVisible) {
        if ($key -eq 'Escape') { Hide-Library; return $true }
        $Event.Handled = $false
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
    if ($mods -eq 'Control' -and $key -eq 'T') {
        $window.Topmost = !$window.Topmost
        Show-Message $(if ($window.Topmost) { 'Always on top. Ctrl+T releases.' } else { 'No longer on top.' })
        return $true
    }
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
    if ($Request.action -eq 'library') {
        if ($Result.error) { $LibraryCount.Text = $Result.error; return }
        if ($Result.category -eq $library.Category) { Fill-Library $Result }
        return
    }
    if ($Request.action -eq 'library_item') {
        if ($Result.error) {
            if ($Request.key -eq $library.Key) { $LibraryPlaceholder.Text = $Result.error }
            return
        }
        Show-LibraryItem $Result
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
$window.add_Closed({ $loops.Stop(); $responses.Stop(); $messages.Stop(); $libraryInput.Stop(); Stop-Sound })
$Rail.add_SizeChanged({ Draw-Notes })
$ShowHelp.add_Click({ Switch-Help })
$ShowProjects.add_Click({ if ($Projects.IsVisible) { Hide-Projects } else { Show-Projects } })
$ProjectFilter.add_TextChanged({ Fill-Projects })
$ShowLibrary.add_Click({ if ($LibraryView.IsVisible) { Hide-Library } else { Show-Library } })
$LibraryFilter.add_TextChanged({ $libraryInput.Stop(); $libraryInput.Start() })
$LibraryList.add_SelectionChanged({ Request-LibraryItem })
$PlaySound.add_Click({ Switch-Sound })
$RevealItem.add_Click({ if ($library.Path) { Start-Process explorer.exe "/select,`"$($library.Path)`"" } })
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
