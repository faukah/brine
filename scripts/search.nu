#!/usr/bin/env nu

# Looks for tunables that make the sea look interesting.
#
# A candidate is the sea with a few tunables changed. Each is run from
# nothing on a small world, once per seed, and scored from two frames taken
# 200 steps apart: by how much structure the last one has at every scale
# between a few particles and a body, and by how much of it moved. The score
# only weeds out the dead, the soups and the frozen. Which of the rest look
# best is for an eye to say, so every round ends in a sheet of its best
# worlds, and the next round changes the ones picked from it.
#
#   search.nu round                     the sea as it is, then 50 changed ones
#   search.nu round --parents "12 31"   50 more, changed from candidates 12 and 31
#   search.nu round --gpus 10           the same, ten candidates at a time, one to a card
#   search.nu sheet                     the best so far, as a picture and a table
#   search.nu try force=0.3 aim=5       one candidate by hand
#   search.nu show 12                   how to run a candidate
#
# Needs a release build of brine and what it loads at run time (`nix
# develop`), and ImageMagick. Results go to `brine/search/<name>` in the
# cache directory: `results.jsonl`, a frame per run, and the sheets.

const root = path self | path dirname | path dirname

# The world every candidate is run on: the sea's density on a sixteenth of
# its area.
const particles = 262144
const grid = 384
const steps = 6000
# Steps between the two frames a run is scored from.
const apart = 200
# Side of a frame in pixels: two to a cell.
const side = 768
const seeds = [1 2]

# What may change: the tunable, where the sea has it, the values it may take,
# and whether it changes by a factor or by an amount. The values stay within
# what the sliders of the window allow, so a find can be looked at there.
const space = [
  [name at lo hi log];
  [force 0.1 0.02 1.0 true]
  [glide 0.6 0.2 0.97 false]
  [cling 48.0 6.0 64.0 true]
  [aim 3.0 0.0 8.0 false]
  [flock 0.0 0.0 1.0 false]
  [crowd 0.0 0.0 0.05 false]
  [noise 0.0 0.0 0.2 false]
  [speed 0.6 0.2 2.0 false]
  [sun 0.02 0.005 0.05 true]
  [suns 8.0 2.0 48.0 true]
  [glow 3.0 0.8 3.0 true]
  [drift 0.3 0.1 3.0 true]
  [age_scale 1000.0 200.0 8000.0 true]
  [spawn_prob 0.05 0.0001 0.5 true]
  [leak 0.03 0.003 0.15 true]
  [absorb 0.05 0.01 0.3 true]
  [sense_gain 3.0 0.3 12.0 true]
  [signal 1.0 0.2 4.0 true]
  [presence 1.0 0.0 4.0 false]
  [tox 1.0 0.0 1.0 false]
  [heat 0.1 0.0 0.6 false]
  [crave 1.0 0.0 1.0 false]
  [turf 5.0 1.0 32.0 true]
  [roam 0.01 0.001 0.3 true]
  [mut_chem 0.04 0.005 0.3 true]
]

# Blocks of pixels a frame is averaged over to tell its structure apart by
# scale: band k is what is lost between blocks of 2^k pixels and of twice
# that.
const bands = [0 1 2 3 4 5 6 7]
# The bands a body shows in: from two cells to thirty-two.
const body_bands = [2 3 4 5 6]
# The block movement is read at: four cells, so that one particle's jitter
# averages out and a heap on its way does not.
const move_block = 8

def main [] {
  help main
}

# Where a search keeps what it found.
def home [name: string]: nothing -> path {
  let cache = $env.XDG_CACHE_HOME? | default ($env.HOME | path join .cache)
  let dir = $cache | path join brine search $name
  mkdir ($dir | path join frames) ($dir | path join scratch)
  $dir
}

def results [dir: path]: nothing -> list<any> {
  let file = $dir | path join results.jsonl
  if not ($file | path exists) { return [] }
  open --raw $file | lines | each { from json }
}

def keep [dir: path, candidate: record] {
  ($candidate | to json --raw) + "\n" | save --append ($dir | path join results.jsonl)
}

# A draw from the standard normal distribution.
def gauss []: nothing -> float {
  let u = random float 0.000001..1.0
  let v = random float 0.0..1.0
  ((-2.0 * ($u | math ln)) | math sqrt) * ((6.283185307179586 * $v) | math cos)
}

# Three significant digits, so that a find can be typed.
def tidy [x: float]: nothing -> float {
  if $x == 0 { return 0.0 }
  let scale = 10.0 ** (2 - ($x | math abs | math log 10 | math floor))
  ($x * $scale | math round) / $scale
}

# What a candidate has a tunable at.
def value-of [set: list<any>, gene: record]: nothing -> float {
  $set | where name == $gene.name | get value | append $gene.at | first | into float
}

# A tunable moved by a random step, `wide` of its range at one deviation. A
# step past either end of the range comes back in by as much.
def nudge [gene: record, value: float, wide: float]: nothing -> float {
  let z = (gauss) * $wide
  let moved = if $gene.log {
    let lo = $gene.lo | math ln
    let hi = $gene.hi | math ln
    let at = ($value | math ln) + $z * ($hi - $lo)
    let back = if $at < $lo { 2 * $lo - $at } else if $at > $hi { 2 * $hi - $at } else { $at }
    [$lo ([$hi $back] | math min)] | math max | math exp
  } else {
    let at = $value + $z * ($gene.hi - $gene.lo)
    let back = if $at < $gene.lo { 2 * $gene.lo - $at } else if $at > $gene.hi { 2 * $gene.hi - $at } else { $at }
    [$gene.lo ([$gene.hi $back] | math min)] | math max
  }
  if $gene.name == suns { $moved | math round | into float } else { tidy $moved }
}

# A candidate with `count` of its tunables changed.
def change [set: list<any>, count: int, wide: float]: nothing -> list<any> {
  let genes = $space | shuffle | first $count
  let kept = $set | where name not-in $genes.name
  let changed = $genes | each {|gene| { name: $gene.name, value: (nudge $gene (value-of $set $gene) $wide) } }
  # what ended up where the sea has it is no change
  $kept ++ $changed | where {|s| $s.value != ($space | where name == $s.name | first | get at) } | sort-by name
}

# The mean squared difference between a frame averaged over blocks of
# `block` pixels and over blocks of twice that: its structure at that scale.
def band [frame: path, block: int]: nothing -> float {
  let cells = $side // $block
  (^magick $frame -alpha off -filter box -resize $"($cells)x($cells)!"
    "(" +clone -resize 50% -filter point -resize 200% ")"
    -metric MSE -compare -format "%[distortion]" info:) | into float
}

# How much of what a frame showed at `move_block` pixels is elsewhere in a
# later one: 0 if nothing moved, 1 if the two have nothing in common.
def movement [early: path, late: path]: nothing -> float {
  let cells = $side // $move_block
  let size = $"($cells)x($cells)!"
  let apart = (^magick $early $late -alpha off -filter box -resize $size
    -metric MSE -compare -format "%[distortion]" info:) | into float
  let spread = (^magick $late -alpha off -filter box -resize $size
    -format "%[fx:(standard_deviation.r^2+standard_deviation.g^2+standard_deviation.b^2)/3]" info:) | into float
  if $spread <= 0 { 0.0 } else { [1.0 ($apart / (2 * $spread))] | math min }
}

# Runs one world and reads it: what its last stats line says, its structure
# by scale and how much of it moved. Its last frame is kept as `frame`.
#
# `gpu` is the card to run on, or null for the fastest. Runs on different
# cards may go on at the same time: each card has its own scratch files.
def run-world [bin: path, dir: path, set: list<any>, seed: int, frame: path, gpu: any]: nothing -> record {
  let scratch = $dir | path join scratch ($gpu | default 0 | into string)
  mkdir $scratch
  let late = $scratch | path join run.png
  let early = $scratch | path join $"run_($steps - $apart).png"
  let flags = $set | each {|s| [--set $"($s.name)=($s.value)"] } | flatten
  let card = if $gpu == null { [] } else { [--gpu $gpu] }
  let out = (^$bin -n $particles --grid $grid --seed $seed --headless $steps --every $steps
    --shots 2 --shots-over (2 * $apart) --size $side -o $late ...$flags ...$card) | complete
  let stats = $out.stdout | lines | where $it starts-with step | last 1
    | parse -r 'pop\s+(?<pop>\d+)\s+births\s+(?<births>[\d.]+)\s+deaths\s+(?<deaths>[\d.]+)\s+E\s+(?<energy>[\d.]+).*?age\s+(?<age>\d+).*?speed\s+(?<speed>[\d.]+)\s+still\s+(?<still>\d+)%'
  if $out.exit_code != 0 or ($stats | is-empty) {
    return { seed: $seed, ok: false, why: ($out.stderr | lines | last 3 | str join " ") }
  }
  let s = $stats | first
  cp $late $frame
  {
    seed: $seed
    ok: true
    pop: ($s.pop | into int)
    births: ($s.births | into float)
    deaths: ($s.deaths | into float)
    energy: ($s.energy | into float)
    age: ($s.age | into int)
    speed: ($s.speed | into float)
    still: ($s.still | into int)
    bands: ($bands | each {|k| band $late (2 ** $k) })
    moved: (movement $early $late)
    frame: $frame
  }
}

# What a run is worth. Nothing, if the world died out or turned over too
# fast for anything to last. Otherwise the structure at the scales of a body,
# as the geometric mean over them so that it has to be there at every one,
# scaled up or down a little by how much moved against the sea as it is.
def worth [run: record, base_moved: float]: nothing -> float {
  if not $run.ok or $run.pop < $particles / 2 or $run.age < 60 { return 0.0 }
  let body = $body_bands | each {|k| [($run.bands | get $k) 1e-12] | math max | math ln } | math avg | math exp
  let lively = if $base_moved > 0 { [0.25 ([2.0 ($run.moved / $base_moved)] | math min)] | math max } else { 1.0 }
  $body * ($lively | math sqrt) * 10000
}

# Runs a candidate once per seed and scores it by its worse run, since a look
# that shows up only now and then is not worth much.
#
# `base` is how much of the sea as it is moved, which the others are measured
# against, or null for that sea itself. `gpu` is as for `run-world`.
def evaluate [bin: path, dir: path, id: int, base: any, set: list<any>, gen: int, parent: any, gpu: any]: nothing -> record {
  let started = date now
  let runs = $seeds | each {|seed| run-world $bin $dir $set $seed ($dir | path join frames $"($id)-($seed).png") $gpu }
  let good = $runs | where ok
  let moved = if ($good | is-empty) { 0.0 } else { $good.moved | math avg }
  let against = $base | default $moved
  let scores = $runs | each {|run| worth $run $against }
  {
    id: $id
    gen: $gen
    parent: $parent
    set: $set
    score: ($scores | math min)
    moved: $moved
    still: (if ($good | is-empty) { 0 } else { $good.still | math avg | math round })
    seconds: ((date now) - $started | into int | $in / 1_000_000_000 | math round)
    runs: $runs
  }
}

def flags [set: list<any>]: nothing -> string {
  if ($set | is-empty) { "(the sea as it is)" } else { $set | each {|s| $"--set ($s.name)=($s.value)" } | str join " " }
}

def line [c: record]: nothing -> string {
  let score = $c.score | math round --precision 2
  let moved = $c.moved | math round --precision 3
  let failed = $c.runs | where {|run| not $run.ok }
  let why = if ($failed | is-empty) { "" } else { $"  FAILED: ($failed | first | get why)" }
  $"#($c.id) gen ($c.gen) from ($c.parent | default '-')  score ($score)  moved ($moved)  still ($c.still)%  ($c.seconds) s  (flags $c.set)($why)"
}

# What a search has found so far, after running the sea as it is if nothing
# has run yet: it is what every other candidate is measured against.
def begun [bin: path, dir: path, gpu: any]: nothing -> list<any> {
  let all = results $dir
  if not ($all | is-empty) { return $all }
  let base = evaluate $bin $dir 0 null [] 0 null $gpu
  keep $dir $base
  print (line $base)
  [$base]
}

def binary []: nothing -> path {
  let bin = $root | path join target release brine
  if not ($bin | path exists) { error make { msg: $"no build at ($bin): run cargo build --release" } }
  $bin
}

# Runs a round: the sea as it is if nothing has run yet, then `count`
# candidates changed from the parents.
def "main round" [
  --name: string = "sea" # which search this belongs to
  --count: int = 50 # candidates to run
  --parents: string = "" # ids to change, as "3 17 21"; the sea as it is in the first round, else the best six
  --wide: float = 0.15 # how far a change goes, as a share of the tunable's range
  --gpus: int = 1 # cards to run on at the same time, a candidate each
] {
  let bin = binary
  let dir = home $name
  # with one card brine picks it, with several they are told apart by number
  let found = begun $bin $dir (if $gpus > 1 { 0 } else { null })
  let gen = ($found.gen | math max) + 1
  let from = if $parents != "" {
    $parents | split row --regex '[\s,]+' | where $it != "" | each {|id| $found | where id == ($id | into int) | first }
  } else if $gen == 1 {
    $found | where id == 0
  } else {
    $found | where score > 0 | sort-by score --reverse | first 6
  }
  if ($from | is-empty) { error make { msg: "no parents to change" } }
  print $"round ($gen): ($count) candidates from ($from.id | str join ', ')"
  let first = ($found.id | math max) + 1
  let base = $found | where id == 0 | first | get moved
  let todo = 0..<$count | each {|k|
    let parent = $from | shuffle | first
    # the first round casts wide from the one sea, later ones stay near what was picked
    let genes = if $gen == 1 { random int 1..4 } else { random int 1..3 }
    { id: ($first + $k), parent: $parent.id, set: (change $parent.set $genes $wide), card: ($k mod $gpus) }
  }
  let run = {|c, gpu|
    let candidate = evaluate $bin $dir $c.id $base $c.set $gen $c.parent $gpu
    keep $dir $candidate
    print (line $candidate)
  }
  if $gpus <= 1 {
    $todo | each {|c| do $run $c null } | ignore
  } else {
    # a queue for each card, all of them at the same time
    0..<$gpus | each {|card| $todo | where card == $card }
      | par-each --threads $gpus {|queue| $queue | each {|c| do $run $c $c.card } }
      | ignore
  }
  main sheet --name $name --gen $gen
}

# Runs one candidate set by hand, as name=value pairs on top of the sea.
def "main try" [
  --name: string = "sea" # which search this belongs to
  ...pairs: string # tunables, as name=value
] {
  let bin = binary
  let dir = home $name
  let all = begun $bin $dir null
  let set = $pairs | each {|pair|
    let parts = $pair | split row "="
    { name: $parts.0, value: ($parts.1 | into float) }
  } | sort-by name
  let base = $all | where id == 0 | first | get moved
  let candidate = evaluate $bin $dir (($all.id | math max) + 1) $base $set ($all.gen | math max) null null
  keep $dir $candidate
  print (line $candidate)
}

# Draws the best candidates on one sheet, best first, row by row, and lists
# them.
def "main sheet" [
  --name: string = "sea" # which search this belongs to
  --gen: int # only this round's
  --top: int = 20 # how many
] {
  let dir = home $name
  let all = results $dir
  let pool = if $gen == null { $all } else { $all | where gen == $gen }
  let best = $pool | where score > 0 | sort-by score --reverse | first $top
  if ($best | is-empty) {
    print "nothing alive to show"
    return
  }
  let out = $dir | path join (if $gen == null { "sheet.png" } else { $"sheet-($gen).png" })
  # each candidate by the run that scored it: the worse of its two
  let tiles = $best | each {|c|
    let run = $c.runs | where ok | sort-by moved | first
    [-label $"#($c.id)  ($c.score | math round --precision 2)" $run.frame]
  } | flatten
  ^magick montage ...$tiles -tile 5x -geometry 384x384+3+3 -background black -fill white -pointsize 20 $out
  print ($best | each {|c| line $c } | str join "\n")
  let dead = $pool | where score == 0 | length
  print $"($pool | length) candidates, ($dead) dead or failed; sheet: ($out)"
}

# Prints how to run a candidate, at the size it was found at and in the
# window.
def "main show" [
  id: int # the candidate
  --name: string = "sea" # which search it belongs to
] {
  let found = results (home $name) | where id == $id
  if ($found | is-empty) { error make { msg: $"no candidate ($id)" } }
  let c = $found | first
  print (line $c)
  print $"small:  brine -n ($particles) --grid ($grid) (flags $c.set)"
  print $"window: brine (flags $c.set)"
}
