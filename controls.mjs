// The DOM is a responsive projection of the ui.web.Surface accessibility tree.
// Keep control IDs as u64. Dispatch actions through the official Blood host ABI.
import { openWindow } from './host/window.js'
import { A11Y_ACT, A11Y_FLAG, EV } from './host/abi.js'

export const devices = ['t4', 'radeon']
export const scenes = ['gait', 'stabilize', 'walker', 'stack', 'drop', 'cart', 'arm']

function project(frame) {
  const nodes = frame.controls.slice()
  const groups = {}
  const take = (key, n) => {
    const options = nodes.splice(0, n)
    const chosen = options.filter((x) => x.flags & A11Y_FLAG.selected)
    if (chosen.length !== 1 || options.length !== n) throw Error('Invalid Blood control group ' + key)
    groups[key] = { options, index: options.indexOf(chosen[0]), label: chosen[0].name }
  }
  take('device', 2)
  take('scene', 7)
  take('chart', 2)
  take('batch', nodes.length - 13)
  take('peer', 4)
  take('rate', 3)
  take('probe', 4)
  for (const key of ['play', 'ghost']) {
    const option = nodes.shift()
    groups[key] = { options: [option], on: !!(option.flags & A11Y_FLAG.checked), label: option.name }
  }
  return {
    groups,
    gpu: devices[groups.device.index],
    scene: scenes[groups.scene.index],
    batch: Number(groups.batch.label.replace(',', '')),
    accuracy: groups.chart.index === 1,
    peer: groups.peer.index,
    rate: parseFloat(groups.rate.label),
    probe: groups.probe.index,
    playing: groups.play.on,
    ghost: groups.ghost.on,
  }
}

export async function openControls(bytes, reduced = false) {
  const win = await openWindow(bytes, 720, 1200, reduced)
  let clock = 0
  const step = (...event) => project(win.step((clock += 1000 / 60), ...event))
  let state = step()
  const press = (key, index = 0) => {
    const node = state.groups[key]?.options[index]
    if (!node || node.flags & A11Y_FLAG.disabled) throw Error('Invalid control ' + key)
    const id = node.id
    state = step(EV.a11yAction, A11Y_ACT.press, Number(id & 0xffffffffn), Number(id >> 32n))
    return state
  }
  if (reduced && state.playing) press('play')
  return {
    get state() {
      return state
    },
    press,
    close: () => win.close(),
  }
}
