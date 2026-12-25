#!/bin/zsh
# Renders all 3,600 frames and writes the finished film.
#
#   video/remaster-20261207/render.sh RENDERER ASSETS_DIR OUT.mp4
#
# Frames go straight from the renderer to ffmpeg. Each range of frames is its
# own single-threaded process, because concurrent CoreGraphics drawing in one
# process corrupts edges. Narration and music are copied, not re-encoded.
# If it is interrupted, run it again: finished ranges and encoded groups are kept
# beside OUT.mp4, in a folder named for this exact renderer, until the film is
# written.
set -euo pipefail
root=${0:A:h:h:h}
renderer=${1:A} assets=${2:A} out=${3:A}
audio=${AUDIO_FROM:-$root/static/mettle-explainer.mp4}
frames=3600 step=120 group=360 limit=15000000
key=$(cat $renderer $assets/fonts/*.ttf | shasum -a 256 | cut -c1-12)
parts=${out:h}/.parts-$key
mkdir -p $parts

# Tag the RGB input as sRGB/bt709, then convert with the bt709 matrix.
colour="scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int+full_chroma_inp,format=yuv420p"
colour+=",setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709"
export renderer assets parts colour step
seq 0 $step $((frames - 1)) | xargs -P ${JOBS:-5} -n 1 zsh -fc '
  set -euo pipefail
  part=$parts/$(printf %04d $1)
  [[ -f $part.mkv ]] && exit 0
  $renderer --assets $assets --pipe --start-frame $1 --end-frame $(($1 + step)) 2> $part.log |
    ffmpeg -v error -nostdin -y -f rawvideo -pixel_format bgra -video_size 1920x1080 -framerate 30 -i - \
      -vf $colour -c:v libx264 -preset ultrafast -qp 0 -threads 1 $part.tmp.mkv
  mv $part.tmp.mkv $part.mkv' part

# Encode in groups of 360 frames, each starting on its only keyframe, then join
# them without re-encoding. CRF 21 and few keyframes keep the backdrop's fine
# grain, which is there to hide banding, from filling the file: CRF 16 with a
# keyframe every five seconds came to 34.9 MB. On test passages veryfast looked
# the same as slow and took far less CPU.
export crf=${CRF:-21} group
seq 0 $group $((frames - 1)) | xargs -P 3 -n 1 zsh -fc '
  set -euo pipefail
  name=$parts/crf$crf-$(printf %04d $1)
  [[ -f $name.mp4 ]] && exit 0
  for n in $(seq $1 $step $(($1 + group - 1))); do
    print "file $(printf %04d $n).mkv"
  done > $name.txt
  ffmpeg -v error -nostdin -y -threads 1 -f concat -safe 0 -i $name.txt \
    -c:v libx264 -preset veryfast -crf $crf -profile:v high -level:v 4.0 -pix_fmt yuv420p -threads 1 \
    -x264-params aq-mode=3:aq-strength=0.9:deblock=-1,-1:keyint=${group}:scenecut=0 \
    -color_range tv -colorspace bt709 -color_primaries bt709 -color_trc bt709 \
    -fps_mode cfr -r 30 -video_track_timescale 15360 -an $name.tmp.mp4
  mv $name.tmp.mp4 $name.mp4' group

for n in $(seq 0 $group $((frames - 1))); do
  print "file crf$crf-$(printf %04d $n).mp4\nduration $((group / 30))"
done > $parts/list.txt
ffmpeg -v error -nostdin -y -f concat -safe 0 -i $parts/list.txt -i $audio -map 0:v:0 -map 1:a:0 -c copy \
  -video_track_timescale 15360 -movflags +faststart -map_metadata -1 -f mp4 $parts/film.mp4

count=$(ffprobe -v error -select_streams v:0 -show_entries stream=nb_frames -of csv=p=0 $parts/film.mp4)
[[ $count == $frames ]] || { print -u2 "Expected $frames frames, got $count"; exit 1 }
bytes=$(stat -f %z $parts/film.mp4)
(( bytes <= limit )) || { print -u2 "$bytes bytes is over the $limit limit; run again with a higher CRF"; exit 1 }
mv $parts/film.mp4 $out
rm -r $parts
print "$out: $count frames, $bytes bytes"
