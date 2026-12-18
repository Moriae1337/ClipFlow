# The CLI owns discovery and publishes only completed local files.
param([Parameter(Mandatory=$true)][string]$Playlist, [string]$SessionPath)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName PresentationFramework
[xml]$layout = @'
<Window xmlns="http://schemas.microsoft.com/winfx/2006/xaml/presentation"
 Title="ClipFlow" Width="876" Height="594" MinWidth="650" MinHeight="380" AllowDrop="True"
 WindowStartupLocation="CenterScreen" Background="#0C0D0F" Foreground="#DBDFE1"
 FontFamily="Consolas" FontSize="13" UseLayoutRounding="True">
 <Window.Resources>
  <Style TargetType="Button">
   <Setter Property="Foreground" Value="#D9DEDF"/>
   <Setter Property="Cursor" Value="Hand"/>
   <Setter Property="Padding" Value="5,4"/>
   <Setter Property="Template">
    <Setter.Value>
     <ControlTemplate TargetType="Button">
      <Border Background="Transparent" Padding="{TemplateBinding Padding}">
       <ContentPresenter HorizontalAlignment="Center" VerticalAlignment="Center"/>
      </Border>
      <ControlTemplate.Triggers>
       <Trigger Property="IsMouseOver" Value="True"><Setter Property="Foreground" Value="White"/></Trigger>
       <Trigger Property="IsEnabled" Value="False"><Setter Property="Opacity" Value="0.5"/></Trigger>
      </ControlTemplate.Triggers>
     </ControlTemplate>
    </Setter.Value>
   </Setter>
  </Style>
  <Style TargetType="CheckBox">
   <Setter Property="Foreground" Value="#A6B0B4"/>
   <Setter Property="VerticalAlignment" Value="Center"/>
   <Setter Property="Cursor" Value="Hand"/>
  </Style>
  <Style TargetType="Slider">
   <Setter Property="Template">
    <Setter.Value>
     <ControlTemplate TargetType="Slider">
      <Grid Background="Transparent" Height="17">
       <Track Name="PART_Track">
        <Track.DecreaseRepeatButton>
         <RepeatButton Command="Slider.DecreaseLarge">
          <RepeatButton.Template><ControlTemplate><Border Height="2" Background="#68E09F"/></ControlTemplate></RepeatButton.Template>
         </RepeatButton>
        </Track.DecreaseRepeatButton>
        <Track.Thumb>
         <Thumb Width="6" Height="11" Cursor="Hand">
          <Thumb.Template><ControlTemplate><Border Background="#DDE6E1"/></ControlTemplate></Thumb.Template>
         </Thumb>
        </Track.Thumb>
        <Track.IncreaseRepeatButton>
         <RepeatButton Command="Slider.IncreaseLarge">
          <RepeatButton.Template><ControlTemplate><Border Height="2" Background="#464D50"/></ControlTemplate></RepeatButton.Template>
         </RepeatButton>
        </Track.IncreaseRepeatButton>
       </Track>
      </Grid>
     </ControlTemplate>
    </Setter.Value>
   </Setter>
  </Style>
 </Window.Resources>
 <Grid>
  <Grid.RowDefinitions>
   <RowDefinition Height="32"/><RowDefinition Height="*"/><RowDefinition Height="Auto"/>
  </Grid.RowDefinitions>
  <DockPanel Margin="12,0">
   <TextBlock VerticalAlignment="Center" Foreground="#68E09F">&gt; clipflow</TextBlock>
   <Button Name="ShowHelp" Content="?" DockPanel.Dock="Right" ToolTip="Keys and help (F1)"/>
   <CheckBox Name="Pin" DockPanel.Dock="Right" Content="pin" ToolTip="Always on top"/>
   <Button Name="OpenFile" Content="open" DockPanel.Dock="Right" ToolTip="Open a new V0 (Ctrl+O or drop a video)"/>
   <Button Name="ShowSettings" Content="settings" DockPanel.Dock="Right" ToolTip="Folders, models and tools (Ctrl+,)"/>
   <Button Name="ShowProjects" Content="projects" DockPanel.Dock="Right" ToolTip="Switch project or session (Ctrl+P)"/>
   <Button Name="ShowNotes" Content="notes 0" DockPanel.Dock="Right" ToolTip="Review comments (N)"/>
   <CheckBox Name="TrackAgent" DockPanel.Dock="Right" Content="track" Foreground="#FFC172" Margin="0,0,14,0" ToolTip="Follow each agent marker (G)"/>
   <CheckBox Name="Follow" DockPanel.Dock="Right" Content="latest" IsChecked="True" Margin="14,0" ToolTip="Follow new renders"/>
   <TextBlock Name="Status" VerticalAlignment="Center" Foreground="#A6B0B4" Margin="15,0" TextTrimming="CharacterEllipsis"/>
  </DockPanel>
  <Grid Grid.Row="1" Background="Black" ClipToBounds="True">
   <MediaElement Name="Video" LoadedBehavior="Manual" UnloadedBehavior="Close" ScrubbingEnabled="True" Stretch="Uniform" Volume="0.5"/>
   <Image Name="Still" Stretch="Uniform" IsHitTestVisible="False" Visibility="Collapsed"/>
   <Canvas Name="ImageCursor" IsHitTestVisible="False">
    <Path Name="Arrow" Visibility="Collapsed" Fill="#FFC172" Stroke="#111111" StrokeThickness="1.5" Data="M0,0 L1,21 7,15 12,24 16,22 11,13 20,13 Z"/>
   </Canvas>
   <TextBlock Name="Hint" HorizontalAlignment="Center" VerticalAlignment="Center" Foreground="#BDCAD3"
    Text="waiting for render...   F1 help" IsHitTestVisible="False"/>
   <Border Name="Projects" Visibility="Collapsed" Background="#0C0D0F" Padding="14,10">
    <DockPanel>
     <DockPanel DockPanel.Dock="Top" Margin="0,0,0,8">
      <CheckBox Name="ProjectAll" DockPanel.Dock="Right" Content="show all" Margin="10,0,0,0" ToolTip="Include test and cache folders"/>
      <TextBlock Text="filter " VerticalAlignment="Center" Foreground="#70787B"/>
      <TextBox Name="ProjectFilter" Padding="4,2" Background="#181B1E" Foreground="White" CaretBrush="White" BorderBrush="#464D50"/>
     </DockPanel>
     <TextBlock Name="Requirements" DockPanel.Dock="Bottom" Foreground="#70787B" Margin="0,8,0,0" TextWrapping="Wrap"/>
     <TextBlock DockPanel.Dock="Bottom" Foreground="#70787B" Margin="0,6,0,0" Text="Enter opens   Esc back   right list: earlier sessions of this project"/>
     <Grid>
      <Grid.ColumnDefinitions><ColumnDefinition Width="3*"/><ColumnDefinition Width="2*"/></Grid.ColumnDefinitions>
      <ListBox Name="ProjectList" DisplayMemberPath="Label" Background="#101214" Foreground="#DCE1E3" BorderThickness="0"/>
      <ListBox Name="SessionList" Grid.Column="1" DisplayMemberPath="Label" Background="#101214" Foreground="#A6B0B4" BorderThickness="0" Margin="8,0,0,0"/>
     </Grid>
    </DockPanel>
   </Border>
   <Border Name="SettingsView" Visibility="Collapsed" Background="#0C0D0F" Padding="14,10">
    <DockPanel>
     <TextBlock Name="SettingsFile" DockPanel.Dock="Top" Foreground="#70787B" Margin="0,0,0,8" TextTrimming="CharacterEllipsis"/>
     <TextBlock Name="SettingsSystem" DockPanel.Dock="Bottom" Foreground="#70787B" Margin="0,8,0,0" TextWrapping="Wrap"/>
     <TextBlock DockPanel.Dock="Bottom" Foreground="#70787B" Margin="0,6,0,0" TextWrapping="Wrap" Text="Enter saves   Esc back   a running agent uses new values after it restarts"/>
     <Grid>
      <Grid.ColumnDefinitions><ColumnDefinition Width="5*"/><ColumnDefinition Width="4*"/></Grid.ColumnDefinitions>
      <ListBox Name="SettingList" DisplayMemberPath="Label" Background="#101214" Foreground="#DCE1E3" BorderThickness="0"/>
      <StackPanel Grid.Column="1" Margin="12,0,0,0">
       <TextBlock Name="SettingTitle" Foreground="#68E09F"/>
       <TextBlock Name="SettingHelp" TextWrapping="Wrap" Margin="0,4,0,6" Foreground="#DCE1E3"/>
       <TextBox Name="SettingValue" Padding="4,2" Background="#181B1E" Foreground="White" CaretBrush="White" BorderBrush="#464D50"/>
       <StackPanel Orientation="Horizontal" Margin="0,4,0,0">
        <Button Name="BrowseSetting" Content="browse"/>
        <Button Name="SaveSetting" Content="save" Foreground="#68E09F"/>
        <Button Name="ClearSetting" Content="use default"/>
       </StackPanel>
       <TextBlock Name="SettingSource" TextWrapping="Wrap" Margin="0,6,0,0" Foreground="#FFC172"/>
       <TextBlock Name="SettingMessage" TextWrapping="Wrap" Margin="0,4,0,0" Foreground="#9FCBFA"/>
      </StackPanel>
     </Grid>
    </DockPanel>
   </Border>
   <Border Name="Help" Visibility="Collapsed" HorizontalAlignment="Center" VerticalAlignment="Center"
    Background="#F20C0D0F" BorderBrush="#68E09F" BorderThickness="2,0,0,0" Padding="16,12">
    <StackPanel>
     <TextBlock Name="HelpText" Foreground="#DCE1E3"/>
     <TextBlock Text="F1 or Esc closes" Foreground="#70787B" Margin="0,8,0,0"/>
    </StackPanel>
   </Border>
   <Border Name="Details" Visibility="Collapsed" VerticalAlignment="Bottom" HorizontalAlignment="Left"
    Background="#F00C0D0F" BorderBrush="#FFC172" BorderThickness="2,0,0,0" Padding="12" Margin="12" MaxWidth="460">
    <StackPanel>
     <TextBlock Name="EventTitle" Foreground="#FFC172" TextWrapping="Wrap"/>
     <TextBlock Name="EventNote" TextWrapping="Wrap" Margin="0,8,0,7"/>
     <TextBlock Name="Recent" Foreground="#68E09F" Margin="0,0,0,7"/>
    </StackPanel>
   </Border>
  </Grid>
  <StackPanel Grid.Row="2" Margin="7,3,7,5">
   <Border Name="ReviewPanel" Visibility="Collapsed" BorderBrush="#68E09F" BorderThickness="2,0,0,0" Padding="9,3" Margin="5,2">
    <StackPanel>
     <DockPanel>
      <Button Name="Dismiss" Content="close" ToolTip="Esc" DockPanel.Dock="Right"/>
      <Button Name="Decision" Content="resolve" DockPanel.Dock="Right" Foreground="#68E09F"/>
      <Button Name="Jump" Content="original" DockPanel.Dock="Right"/>
      <Button Name="CompareNote" Content="compare" DockPanel.Dock="Right"/>
      <ComboBox Name="NoteList" DisplayMemberPath="Label" MaxDropDownHeight="160"/>
     </DockPanel>
     <TextBlock Name="NoteTitle" Foreground="#68E09F" Margin="0,2" TextWrapping="Wrap"/>
     <ScrollViewer MaxHeight="76" VerticalScrollBarVisibility="Auto">
      <TextBlock Name="NoteBody" TextWrapping="Wrap" Foreground="#DCE1E3"/>
     </ScrollViewer>
     <DockPanel Name="Editor">
      <Button Name="SaveNote" Content="save" ToolTip="Enter" DockPanel.Dock="Right" Foreground="#68E09F"/>
      <TextBox Name="Comment" Padding="5" MaxLength="2000" MaxHeight="80" TextWrapping="Wrap" Background="#181B1E" Foreground="White" CaretBrush="White" BorderBrush="#464D50" VerticalScrollBarVisibility="Auto"/>
     </DockPanel>
    </StackPanel>
   </Border>
   <TextBlock Name="ReviewMessage" Foreground="#9FCBFA" Margin="5,2" TextWrapping="Wrap"/>
   <TextBlock Name="TaskLine" Margin="5,2,5,3" Foreground="#FFC172" TextWrapping="Wrap" Visibility="Collapsed"/>
   <Grid Margin="5,0">
    <Slider Name="Seek" IsMoveToPointEnabled="True" Minimum="0" Maximum="1" IsEnabled="False" VerticalAlignment="Center"/>
    <Canvas Name="Rail" IsHitTestVisible="False" Height="18">
     <Canvas Name="Ticks" IsHitTestVisible="False"/>
     <Path Name="Marker" Visibility="Collapsed" Fill="#FFC172" Data="M0,0 L10,0 6,5 6,16 4,16 4,5 Z"/>
    </Canvas>
   </Grid>
   <DockPanel>
    <Button Name="Mark" DockPanel.Dock="Right" Content="note" ToolTip="Comment on this frame or range (M)" Foreground="#9FCBFA"/>
    <Button Name="Loop" DockPanel.Dock="Right" Content="loop" ToolTip="Loop the [ ] range (L)"/>
    <Button Name="Play" Content="play" Foreground="#68E09F" IsEnabled="False" Width="51" ToolTip="Play or pause (Space)"/>
    <Button Name="Restart" Content="|&lt;" IsEnabled="False" ToolTip="Restart (Home)"/>
    <TextBlock Name="Clock" VerticalAlignment="Center" Foreground="#B9C1C5" Margin="6,0,8,0" Text="00:00 / 00:00"/>
    <Slider Name="Volume" DockPanel.Dock="Right" IsMoveToPointEnabled="True" Minimum="0" Maximum="1" Value="0.5" Width="64" VerticalAlignment="Center" ToolTip="Volume"/>
    <Button Name="Mute" DockPanel.Dock="Right" Content="mute" Width="56"/>
    <Button Name="Agent" DockPanel.Dock="Right" Content="agent --:--" Foreground="#FFC172" ToolTip="Last agent action (I). Follow with G."/>
    <ComboBox Name="Versions" IsEnabled="False" DisplayMemberPath="Label" Foreground="#DBDFE1" MaxDropDownHeight="220">
     <ComboBox.ItemContainerStyle><Style TargetType="ComboBoxItem"><Setter Property="Foreground" Value="#DCE1E3"/><Setter Property="Background" Value="#15191B"/></Style></ComboBox.ItemContainerStyle>
     <ComboBox.Template>
      <ControlTemplate TargetType="ComboBox">
       <Grid>
        <ToggleButton IsChecked="{Binding IsDropDownOpen,RelativeSource={RelativeSource TemplatedParent},Mode=TwoWay}" Cursor="Hand">
         <ToggleButton.Template><ControlTemplate><Border Background="#181B1E"/></ControlTemplate></ToggleButton.Template>
        </ToggleButton>
        <TextBlock Text="{TemplateBinding Text}" IsHitTestVisible="False" Margin="7,0,20,0" TextTrimming="CharacterEllipsis" VerticalAlignment="Center"/>
        <TextBlock Text="v" IsHitTestVisible="False" HorizontalAlignment="Right" Margin="4" Foreground="#98A1A4"/>
        <Popup Name="PART_Popup" Placement="Bottom" IsOpen="{TemplateBinding IsDropDownOpen}" AllowsTransparency="True">
         <Border Background="#15191B" MinWidth="160"><ScrollViewer MaxHeight="220"><ItemsPresenter/></ScrollViewer></Border>
        </Popup>
       </Grid>
      </ControlTemplate>
     </ComboBox.Template>
    </ComboBox>
   </DockPanel>
  </StackPanel>
 </Grid>
</Window>
'@
$window = [Windows.Markup.XamlReader]::Load([Xml.XmlNodeReader]::new($layout))
$TaskLine = $window.FindName('TaskLine')
$Recent = $window.FindName('Recent')
$TrackAgent = $window.FindName('TrackAgent')
foreach ($name in 'Video','Hint','Play','Restart','Seek','Clock','Volume','Mute','Versions','Follow','Pin','Status','Details','EventTitle','EventNote','Marker','Rail','ImageCursor','Arrow','Agent') {
    Set-Variable -Name $name -Value $window.FindName($name)
}
$state = @{ Items=@(); Current=''; Ready=$false; Playing=$false; Ended=$false; Busy=$false; At=0.0; Last='' }
. (Join-Path $PSScriptRoot 'live_review.ps1')

function Set-Playback([bool]$Running) {
    $state.Playing = $Running
    if ($Running) {
        Hide-Still
        if ($state.Ended) { $Video.Position = [TimeSpan]::Zero; $state.Ended = $false }
        $Video.Play()
        $Play.Content = 'pause'
    } else {
        $Video.Pause()
        $Play.Content = 'play'
    }
}

function Show-Revision($Item) {
    if (!$Item -or $Item.Id -eq $state.Current) { return }
    if ($state.Ready) {
        $state.At = Get-Position
    }
    if ($null -ne $review.JumpAt) { $state.At = $review.JumpAt; $review.JumpAt = $null }
    $state.Ready = $false
    $state.Ended = $false
    $state.Current = $Item.Id
    Start-Review
    $state.ShownAt = $null
    $state.CueText = $state.Cue = $null
    if ($TrackAgent.IsChecked) { $state.At = 0.0 }
    $state.MarkerFile = $Item.Marker
    Read-Cue
    $state.Target = $null
    $Play.IsEnabled = $Restart.IsEnabled = $Seek.IsEnabled = $false
    $Hint.Text = 'Opening preview...'
    $Hint.Visibility = 'Visible'
    $Video.Close()
    $Video.Source = [Uri]::new($Item.Path)
    $Video.Pause()
}

function Select-Latest {
    if (!$state.Items.Count) { return }
    $state.Busy = $true
    $Versions.SelectedIndex = $state.Items.Count - 1
    $state.Busy = $false
    Show-Revision $Versions.SelectedItem
}

function Read-Revisions {
    try { $text = [IO.File]::ReadAllText($Playlist) } catch [IO.IOException] { return }
    if ($state.Last -eq $text) { return }
    $state.Last = $text
    $state.FocusKey = $null
    $state.Busy = $true
    $Versions.Items.Clear()
    $state.Items = @(ConvertFrom-Json -InputObject $text | ForEach-Object { $_ })
    foreach ($entry in $state.Items) {
        $label = 'V{0:D2}  -  {1}' -f $Versions.Items.Count, $entry.name
        $index = $Versions.Items.Add([pscustomobject]@{Label=$label; Id=$entry.id; Path=$entry.path; Marker=$entry.marker})
        if ($entry.id -eq $state.Current) { $Versions.SelectedIndex = $index }
    }
    $Versions.IsEnabled = $state.Items.Count -gt 0 -and !$review.Editing
    $state.Busy = $false
    if (!$state.Items.Count) {
        Hide-Still
        Clear-Range
        $review.Clock = $null
        $Ticks.Children.Clear()
        $Video.Close()
        $state.Current = ''
        $state.MarkerFile = $state.Target = $state.ShownAt = $null
        $state.Ready = $state.Playing = $state.Ended = $false
        $state.At = 0.0
        $Play.Content = 'play'
        $Play.IsEnabled = $Restart.IsEnabled = $Seek.IsEnabled = $false
        $Hint.Text = 'waiting for first render...'
        $Hint.Visibility = 'Visible'
        $Clock.Text = '00:00 / 00:00'
        $Seek.Value = 0
        $Follow.IsChecked = $true
    }
    if ($Follow.IsChecked -or !$state.Current -or $Versions.SelectedIndex -lt 0) { Select-Latest }
}

function Format-Clock([double]$Seconds) {
    return '{0:00}:{1:00}' -f [math]::Floor($Seconds/60), [math]::Floor($Seconds%60)
}

$Video.add_MediaOpened({
    if (!$Video.NaturalDuration.HasTimeSpan) { return }
    $Seek.Maximum = $Video.NaturalDuration.TimeSpan.TotalSeconds
    if ($state.At -ge $Seek.Maximum) { $state.At = [math]::Max(0.0,$Seek.Maximum - 0.001) }
    $Hint.Visibility = 'Collapsed'
    $state.Ready = $true
    $Play.IsEnabled = $Restart.IsEnabled = $Seek.IsEnabled = $true
    Set-Playback $state.Playing
    $Video.Position = [TimeSpan]::FromSeconds($state.At)
    Sync-PausedFrame
})
$Video.add_MediaFailed({
    $Hint.Text = 'Cannot play this file. Try an H.264 MP4 or another version.'
    $Hint.Visibility = 'Visible'
    $state.Ready = $false
    $state.Playing = $false
    $Play.Content = 'play'
})
$Video.add_MediaEnded({
    if ($review.Loop) { Restart-Loop; return }
    Set-Playback $false
    $state.Ended = $true
})
function Start-ManualPlayback([bool]$RestartVideo) {
    $TrackAgent.IsChecked = $false
    if ($RestartVideo) { $Video.Position = [TimeSpan]::Zero }
    Set-Playback ($RestartVideo -or !$state.Playing)
}

$Play.add_Click({ Start-ManualPlayback $false })
$Video.add_MouseLeftButtonDown({ if ($state.Ready) { Start-ManualPlayback $false } })
$Restart.add_Click({ Start-ManualPlayback $true })
$Seek.add_ValueChanged({
    if ($state.Ready -and !$state.Busy) {
        Hide-Still
        $TrackAgent.IsChecked = $false
        $Video.Position = [TimeSpan]::FromSeconds($Seek.Value)
        $state.Ended = $false
    }
})
$Volume.add_ValueChanged({ $Video.Volume = $Volume.Value; $Video.IsMuted = $false; $Mute.Content = 'mute' })
$Mute.add_Click({
    $Video.IsMuted = !$Video.IsMuted
    $Mute.Content = if ($Video.IsMuted) { 'unmute' } else { 'mute' }
})
$Pin.add_Click({ $window.Topmost = $Pin.IsChecked })
$Follow.add_Click({
    if ($Follow.IsChecked) { Select-Latest }
    else { $TrackAgent.IsChecked = $false }
})
$Versions.add_SelectionChanged({
    if (!$state.Busy -and $Versions.SelectedItem) {
        $TrackAgent.IsChecked = $false
        $Follow.IsChecked = $false
        Show-Revision $Versions.SelectedItem
    }
})
function Read-Cue {
    $file = $state.MarkerFile
    if (!$file -or ![IO.File]::Exists($file)) {
        $state.Cue = $state.CueText = $null
        return
    }
    try {
        $json = [IO.File]::ReadAllText($file)
        if ($json -ne $state.CueText) {
            $state.Cue = ConvertFrom-Json -InputObject $json
            $state.CueText = $json
        }
    } catch { return }
}

function Update-Marker {
    $Arrow.Visibility = 'Collapsed'
    $Marker.Visibility = 'Collapsed'
    $cue = if ($state.Ready) { $state.Cue }
    if ($cue -and $TrackAgent.IsChecked -and $null -ne $state.ShownAt) {
        foreach ($sample in $cue.recent) {
            if ($sample.updated -gt $state.ShownAt -and $sample.seconds -ge 0 -and $sample.seconds -lt $Seek.Maximum) {
                $cue = $sample
                break
            }
        }
    }
    $state.Target = $null
    if (!$cue -or $cue.seconds -lt 0 -or $cue.seconds -ge $Seek.Maximum) {
        $Agent.Content = if ($TrackAgent.IsChecked) { 'waiting...' } else { 'agent --:--' }
        $EventTitle.Text = 'No agent marker for this version'
        $EventNote.Text = 'Waiting for a review or a published edit note.'
        return
    }
    $at = [double]$cue.seconds
    $state.Target = $at
    if ($TrackAgent.IsChecked -and ($null -eq $state.ShownAt -or $cue.updated -ne $state.ShownAt)) {
        $Video.Position = [TimeSpan]::FromSeconds($at)
        $state.Ended = $false
        $state.ShownAt = $cue.updated
    }
    $Agent.Content = 'agent ' + (Format-Clock $at)
    $when = [DateTimeOffset]::FromUnixTimeSeconds([long]$cue.updated).LocalDateTime.ToString('HH:mm:ss')
    $EventTitle.Text = 'Last action ' + $when + ' | ' + $cue.action + ' @ ' + $at.ToString('0.000') + 's'
    $EventNote.Text = if ($cue.note) { $cue.note } else { 'Position marked by the editor.' }
    [Windows.Controls.Canvas]::SetLeft($Marker,($Rail.ActualWidth-6)*$at/$Seek.Maximum-2)
    $Marker.Visibility = 'Visible'
    if ($cue.point.Count -eq 2 -and [math]::Abs($Video.Position.TotalSeconds-$at) -lt 0.25 -and $Video.NaturalVideoWidth -gt 0 -and $Video.NaturalVideoHeight -gt 0) {
        $scale = [math]::Min($ImageCursor.ActualWidth/$Video.NaturalVideoWidth,$ImageCursor.ActualHeight/$Video.NaturalVideoHeight)
        $x = $ImageCursor.ActualWidth/2 + ($cue.point[0]-0.5)*$Video.NaturalVideoWidth*$scale
        $y = $ImageCursor.ActualHeight/2 + ($cue.point[1]-0.5)*$Video.NaturalVideoHeight*$scale
        [Windows.Controls.Canvas]::SetLeft($Arrow,$x)
        [Windows.Controls.Canvas]::SetTop($Arrow,$y)
        $Arrow.Visibility = 'Visible'
    }
}

function Switch-Details {
    $Details.Visibility = if ($Details.IsVisible) { 'Collapsed' } else { 'Visible' }
}

function Select-Tracked {
    if ($state.FocusKey) {
        foreach ($item in $Versions.Items) {
            if ([IO.Path]::GetFileName($item.Marker) -eq ".agent-$($state.FocusKey).json") {
                $state.Busy = $true
                $Versions.SelectedItem = $item
                $state.Busy = $false
                Show-Revision $item
                return
            }
        }
    }
    Select-Latest
}

$TrackAgent.add_Checked({
    Hide-Still
    Clear-Range
    $state.ShownAt = $null
    $Follow.IsChecked = $true
    if ($state.Ready) { Set-Playback $false }
    $state.Playing = $false
    Select-Tracked
    Update-Marker
})
$TrackAgent.add_Unchecked({ $state.ShownAt = $null })

function Switch-Tracking {
    $TrackAgent.IsChecked = !$TrackAgent.IsChecked
}

$Agent.add_Click({ Switch-Details })
$window.add_PreviewKeyDown({
    param($sender,$event)
    if ($Versions.IsDropDownOpen -or $NoteList.IsDropDownOpen) { return }
    if (Invoke-ReviewKey $event) { return }
    if ($event.Key -eq 'G') {
        if (!$event.IsRepeat) { Switch-Tracking }
        $event.Handled = $true
        return
    }
    if ($event.Key -eq 'I') { Switch-Details; $event.Handled = $true; return }
    if (!$state.Ready) { return }
    switch ($event.Key) {
        'Space' { Start-ManualPlayback $false }
        'Home' { Start-ManualPlayback $true }
        default { return }
    }
    $event.Handled = $true
})
function Read-Activity {
    if (!$SessionPath) { return }
    $file = [IO.Path]::Combine([IO.Path]::GetDirectoryName($SessionPath), '.activity.json')
    try {
        $raw = if ([IO.File]::Exists($SessionPath)) { [IO.File]::ReadAllText($SessionPath) }
        $data = if ([IO.File]::Exists($file)) { [IO.File]::ReadAllText($file) }
        if ($state.Loaded -and $raw -eq $state.Progress -and $data -eq $state.Activity) { return }
        $job = if ($raw) { ConvertFrom-Json -InputObject $raw }
        $events = if ($data) { ConvertFrom-Json -InputObject $data }
    } catch { return }
    $state.Loaded = $true
    $state.Progress = $raw
    $state.Activity = $data
    $rows = @($events | Where-Object { $_ -and $_.started -ge [double]$job.started })
    $Recent.Text = ($rows | Select-Object -Last 5 | ForEach-Object {
        $stamp = [DateTimeOffset]::FromUnixTimeSeconds([long]$_.updated).LocalDateTime.ToString('HH:mm:ss')
        "$stamp  $($_.route)  $($_.phase)"
    }) -join [Environment]::NewLine
    $last = $rows[-1]
    if ($last -and $last.updated -ge [double]$job.updated) {
        $suffix = if ($last.phase -eq 'started') { '' } else { " / $($last.ms) ms" }
        if ($last.preview_failed) { $suffix += ' / preview unavailable' }
        $TaskLine.Text = "> $($last.route) / $($last.phase)$suffix"
        # A non-media call may have finished in the same notification burst.
        $focus = $rows | Where-Object { $_.marker -or $_.render } | Select-Object -Last 1
        if ($focus -and $focus.call -ne $state.FocusCall) {
            $state.FocusCall = $focus.call
            $state.FocusKey = if ($focus.marker) { $focus.marker } else { $focus.render }
            if ($TrackAgent.IsChecked) { Select-Tracked }
        }
    } elseif ($job) {
        $TaskLine.Text = '> ' + $job.title + ' / ' + $job.message
    } else {
        $TaskLine.Text = '> waiting for MCP activity'
    }
    $TaskLine.Visibility = 'Visible'
}

function Read-Live {
    Read-Revisions
    Read-Activity
    Read-Cue
    Sync-Notes
}

# The CLI wakes the UI after directory notifications. Coalesce pending messages.
$window.add_SourceInitialized({
    $handle = [Windows.Interop.WindowInteropHelper]::new($window).Handle
    $state.Hook = [Windows.Interop.HwndSourceHook]{
        param($hwnd,$message,$wParam,$lParam,[ref]$handled)
        if ($message -eq 0x8043 -and !$state.Pending) {
            $state.Pending = $true
            [void]$window.Dispatcher.BeginInvoke([action]{
                $state.Pending = $false
                Read-Live
            })
        }
        return [IntPtr]::Zero
    }
    [Windows.Interop.HwndSource]::FromHwnd($handle).AddHook($state.Hook)
    [Console]::Out.WriteLine($handle.ToInt64())
    [Console]::Out.Flush()
    Read-Live
})

# Only the local playback clock, cursor geometry and queued cues need animation.
$timer = [Windows.Threading.DispatcherTimer]::new()
$timer.Interval = [TimeSpan]::FromMilliseconds(150)
$timer.add_Tick({
    Update-Marker
    if ($state.Items.Count -eq 0) { $Status.Text = 'Waiting for renders' }
    elseif ($state.Current -ne $state.Items[-1].id) { $Status.Text = 'Newer version available' }
    else { $Status.Text = $Versions.SelectedItem.Label }
    if ($state.Ready) {
        $state.Busy = $true
        if (!$Seek.IsMouseCaptureWithin) { $Seek.Value = Get-Position }
        Update-Clock
        $state.Busy = $false
    }
})
$window.add_Closed({ $timer.Stop(); $Video.Close() })
if ($MyInvocation.InvocationName -ne '.') {
    $timer.Start()
    [void]$window.ShowDialog()
}
