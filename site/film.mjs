// Native playback works without the benchmark's WebAssembly runtime.
const video = document.querySelector('#tour')
const film = document.querySelector('#film')
const chapters = film.querySelector('.chapters')
const links = [...chapters.querySelectorAll('button')]
const speedups = document.querySelector('#speedups')
let cue = location.hash === '#speedups' ? Number(speedups.dataset.at) : undefined

function updateChapter() {
  const time = cue ?? video.currentTime
  const active = links.findLast((el) => Number(el.dataset.at) <= time + 0.001)
  for (const el of links) {
    if (el === active && (!video.paused || time > 0)) el.setAttribute('aria-current', 'true')
    else el.removeAttribute('aria-current')
  }
}
function seek() {
  if (cue === undefined) return
  video.currentTime = cue
  cue = undefined
}
for (const button of links) {
  button.addEventListener('click', () => {
    cue = Number(button.dataset.at)
    if (video.readyState >= 1) seek()
    const rect = video.getBoundingClientRect()
    if (rect.top < 0 || rect.bottom > innerHeight) video.scrollIntoView({ block: 'center' })
    video.play().catch(() => video.focus({ preventScroll: true }))
    updateChapter()
  })
}
window.addEventListener('hashchange', () => {
  if (!['#film', '#speedups'].includes(location.hash)) return
  if (location.hash === '#speedups') cue = Number(speedups.dataset.at)
  else if (video.paused) cue = 0
  if (video.readyState >= 1) seek()
  film.scrollIntoView({ block: 'center' })
  updateChapter()
})
video.addEventListener('loadedmetadata', seek)
video.addEventListener('timeupdate', updateChapter)
video.addEventListener('play', updateChapter)
video.addEventListener('ended', () => {
  for (const el of links) el.removeAttribute('aria-current')
})
chapters.hidden = false
updateChapter()
