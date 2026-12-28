# Benchmark and verification runs use the public anySim executable.
# Keep timings sequential on one device. All work counts are fixed.
OUT ?= build/evidence
SIM := build/anysim
REPEATS := --samples 15 --seed 618
PLAIN := --worlds 4096 --steps 64 --control hold --samples 15 --replays 8 --seed 618
WALK := --worlds 4096 --steps 32 --replays 1 $(REPEATS)
TRIAL := --worlds 1024 --steps 360 --generations 128 --rate 0.22 --sigma 0.18
.PHONY: evidence previews
.NOTPARALLEL: evidence
evidence: all build/controller
	mkdir -p $(OUT)
	$(SIM) device > $(OUT)/device.json
	$(SIM) bench cartpole --worlds 1048576 --steps 256 --replays 1 $(REPEATS) > $(OUT)/million.json
	$(SIM) bench cartpole --worlds 65536 --steps 256 --replays 4 $(REPEATS) > $(OUT)/cartpole.json
	$(SIM) bench cartpole --worlds 65536 --steps 256 --replays 4 $(REPEATS) --fusion 1 > $(OUT)/cartpole-single.json
	$(SIM) bench reacher --worlds 65536 --steps 128 --replays 16 $(REPEATS) > $(OUT)/reacher.json
	$(SIM) bench balance --worlds 16384 --steps 64 --replays 4 $(REPEATS) > $(OUT)/balance.json
	$(SIM) bench push --worlds 8192 --steps 64 --replays 1 $(REPEATS) > $(OUT)/push.json
	$(SIM) bench tower --worlds 2048 --steps 16 --replays 1 $(REPEATS) > $(OUT)/tower.json
	$(SIM) bench tower --worlds 2048 --steps 32 --substeps 2 --iterations 3 --warm-start 1 --replays 1 $(REPEATS) > $(OUT)/warm.json
	$(SIM) bench rack --worlds 512 --steps 16 --replays 1 $(REPEATS) > $(OUT)/rack.json
	$(SIM) bench walker $(WALK) > $(OUT)/walker.json
	$(SIM) bench walker $(WALK) --fusion 1 > $(OUT)/walker-single.json
	$(SIM) bench walker $(WALK) --controller build/feedback.spv > $(OUT)/walker-feedback.json
	$(SIM) bench walker $(WALK) --env examples/pace/env.json --controller build/feedback.spv > $(OUT)/pace-external.json
	$(SIM) bench walker $(WALK) --env examples/pace/env.json --control inline --fusion 1 > $(OUT)/pace-single.json
	$(SIM) bench walker $(WALK) --env examples/pace/env.json --control inline > $(OUT)/pace.json
	$(SIM) bench walker --worlds 32768 --steps 32 --samples 9 --seed 618 --replays 1 > $(OUT)/walker-large.json
	$(SIM) bench cartpole $(PLAIN) > $(OUT)/resident.json
	$(SIM) bench cartpole $(PLAIN) --fusion 1 > $(OUT)/unfused.json
	$(SIM) bench cartpole $(PLAIN) --mode record > $(OUT)/record.json
	$(SIM) bench cartpole $(PLAIN) --mode upload > $(OUT)/upload.json
	$(SIM) bench cartpole $(PLAIN) --mode host > $(OUT)/host.json
	$(SIM) tune walker --worlds 2048 --steps 32 --seed 618 --samples 7 --replays 2 > $(OUT)/tuning.json
	$(SIM) run tower --worlds 8 --substeps 2 --iterations 3 --warm-start 1 --steps 1800 > $(OUT)/stack-30s.json
	$(SIM) run walker --worlds 4096 --steps 599 --seed 3618 --controller build/feedback.spv > $(OUT)/gait-3618.json
	$(SIM) run walker --worlds 4096 --steps 599 --seed 766613 --controller build/feedback.spv > $(OUT)/gait-766613.json
	$(SIM) run walker --worlds 4096 --steps 599 --seed 23456789 --controller build/feedback.spv > $(OUT)/gait-23456789.json
	$(SIM) plan cartpole --worlds 256 --steps 500 --seed 46279 > $(OUT)/plan-cartpole.json
	$(SIM) plan reacher --worlds 512 --steps 250 --seed 46279 > $(OUT)/plan-reacher.json
	$(SIM) plan examples/lift.json --worlds 64 --steps 150 --seed 46279 > $(OUT)/plan-lift.json
	$(SIM) plan push --worlds 128 --steps 240 --lookahead 32 --seed 46279 > $(OUT)/plan-push.json
	$(SIM) run examples/ricochet.json --worlds 1 --steps 1 > $(OUT)/ricochet.json
	build/controller > $(OUT)/native.json
	$(SIM) train cartpole --seed 42 --save $(OUT)/cartpole-policy.json > $(OUT)/train-cartpole.json
	$(SIM) train cartpole --hidden 8 --generations 64 --save $(OUT)/neural-policy.json > $(OUT)/train-neural.json
	$(SIM) train balance --worlds 2048 --steps 400 --generations 64 --save $(OUT)/balance-policy.json > $(OUT)/train-balance.json
	$(SIM) train swingup $(TRIAL) --save $(OUT)/swingup-policy.json > $(OUT)/train-swingup.json
	$(SIM) train swingup $(TRIAL) --hidden 8 --save $(OUT)/swingup-neural-policy.json > $(OUT)/train-swingup-neural.json
	$(SIM) eval cartpole --seed 89173 --worlds 65536 --policy $(OUT)/cartpole-policy.json > $(OUT)/eval-cartpole.json
	$(SIM) eval balance --seed 89173 --worlds 4096 --steps 400 --policy $(OUT)/balance-policy.json > $(OUT)/eval-balance.json
	$(SIM) eval swingup --seed 89173 --worlds 4096 --steps 360 --policy $(OUT)/swingup-policy.json > $(OUT)/eval-swingup.json
	$(SIM) eval swingup --seed 89173 --worlds 4096 --steps 360 --policy $(OUT)/swingup-neural-policy.json > $(OUT)/eval-swingup-neural.json
	$(SIM) eval swingup --seed 89173 --worlds 4096 --steps 360 --substeps 16 --iterations 16 --policy $(OUT)/swingup-policy.json > $(OUT)/eval-swingup-fine.json
	mkdir -p $(OUT)/ppo
	@set -eu; for seed in 42 188 2112 452819 971353; do \
	    $(SIM) ppo cartpole --worlds 1024 --seed $$seed --updates 64 --save $(OUT)/ppo/cartpole-$$seed.json > $(OUT)/ppo/train-cartpole-$$seed.json; \
	    $(SIM) eval cartpole --worlds 65536 --seed 89173 --policy $(OUT)/ppo/cartpole-$$seed.json > $(OUT)/ppo/eval-cartpole-$$seed.json; \
	    $(SIM) ppo balance --worlds 512 --seed $$seed --updates 128 --save $(OUT)/ppo/balance-$$seed.json > $(OUT)/ppo/train-balance-$$seed.json; \
	    $(SIM) eval balance --worlds 4096 --seed 89173 --steps 400 --policy $(OUT)/ppo/balance-$$seed.json > $(OUT)/ppo/eval-balance-$$seed.json; \
	done
	$(SIM) ppo reacher --worlds 512 --seed 42 --updates 128 > $(OUT)/ppo/train-reacher-42.json
	$(SIM) ppo push --worlds 512 --seed 42 --updates 128 > $(OUT)/ppo/train-push-42.json
previews: all
	mkdir -p $(OUT)
	$(SIM) render walker --steps 14 --spp 24 --save $(OUT)/walkers.png > $(OUT)/walkers-image.json
	$(SIM) render rack --worlds 1 --width 960 --height 560 --steps 33 --spp 24 --save $(OUT)/rack.png > $(OUT)/rack-image.json
	$(SIM) render push --worlds 1 --width 480 --height 320 --steps 24 --spp 16 --save $(OUT)/color.png > $(OUT)/rgb-image.json
	$(SIM) render push --worlds 1 --width 480 --height 320 --steps 24 --spp 1 --channel depth --save $(OUT)/depth.png > $(OUT)/depth-image.json
	$(SIM) render push --worlds 1 --width 480 --height 320 --steps 24 --spp 1 --channel labels --save $(OUT)/labels.png > $(OUT)/labels-image.json

# Six complete rounds, reversing each comparison in alternating rounds.
# Reuse the primary work counts so the ending states are directly comparable.
.PHONY: crosscheck
crosscheck: all
	mkdir -p $(OUT)/rounds
	@set -eu; for i in 1 2 3 4 5 6; do \
	    case "$$i" in \
	      1|3|5) modes="million cartpole cartpole-single walker-large walker walker-single pace-external pace-single pace resident unfused record upload host" ;; \
	      *) modes="host upload record unfused resident pace pace-single pace-external walker-single walker walker-large cartpole-single cartpole million" ;; \
	    esac; \
	    for m in $$modes; do \
	        case "$$m" in \
	            million) args="cartpole --worlds 1048576 --steps 256 --replays 1 $(REPEATS)" ;; \
	            cartpole*) args="cartpole --worlds 65536 --steps 256 --replays 4 $(REPEATS)" ;; \
	            walker-large) args="walker --worlds 32768 --steps 32 --samples 9 --seed 618 --replays 1" ;; \
	            walker*) args="walker $(WALK)" ;; \
	            pace*) args="walker $(WALK) --env examples/pace/env.json" ;; \
	            *) args="cartpole $(PLAIN)" ;; \
	        esac; \
	        case "$$m" in \
	            pace-external) args="$$args --controller build/feedback.spv" ;; \
	            pace*) args="$$args --control inline" ;; \
	            host|upload|record) args="$$args --mode $$m" ;; \
	        esac; \
	        case "$$m" in unfused|*-single) args="$$args --fusion 1" ;; esac; \
	        $(SIM) bench $$args > $(OUT)/rounds/$$m-$$i.json; \
	    done; \
	    echo "Completed comparison round $$i"; \
	done

# Optional stress suite. Leave headroom for the display and driver.
# Use the compact layout and keep each submit small on a shared device.
SCALE_OPTS := --compact --work-limit 16777216
.PHONY: scale scale-check scale-pace
.NOTPARALLEL: scale
scale: scale-check scale-pace
scale-check: all
	mkdir -p $(OUT)/scale
	$(SIM) bench cartpole --worlds 4194304 --steps 256 --replays 1 $(REPEATS) > $(OUT)/scale/cartpole-max.json
	@set -eu; for n in 65536 262144 524288 1048576; do \
		$(SIM) bench walker $(SCALE_OPTS) --worlds $$n --steps 4 --samples 9 --replays 1 --seed 618 \
	        > $(OUT)/scale/walker-$$n.json; \
	    echo "Completed $$n walkers"; \
	done
	$(SIM) tune walker $(SCALE_OPTS) --worlds 1048576 --steps 4 --samples 3 --replays 1 --seed 618 --fusion 1 > $(OUT)/scale/exact.json
scale-pace: all
	mkdir -p $(OUT)/scale
	$(SIM) bench walker $(SCALE_OPTS) --worlds 1048576 --steps 1 --samples 99 --seed 3618 --replays 6 \
	    --control inline --env examples/pace/env.json > $(OUT)/scale/pace.json
