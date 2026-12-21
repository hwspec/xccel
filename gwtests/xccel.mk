#
# Repository-specific settings for gwtests/Makefile.gw (xccel)
#

# default module: chiseltop= in ../.gwconfig; override on the command line:
#   make -f Makefile.gw braggnn_inference_opt HWMODULENAME=AxiXccelOpt SIM_BUILD=sim_build_opt
#   make -f Makefile.gw braggnn_inference_opt HWMODULENAME=AxiXccelOptN SIM_BUILD=sim_build_optn
#   make -f Makefile.gw braggnn_inference_opt HWMODULENAME=AxiXccelOpt9 SIM_BUILD=sim_build_opt9
HWMODULENAME ?= $(or $(shell sed -n 's/^chiseltop=xccel\.//p' ../.gwconfig 2>/dev/null),AxiXccel)
BRIDGEBN=xccel_bridge
TOPNAME=wrapper
SRCDIR = $(abspath ../generated/$(HWMODULENAME))

TARGETS=matmul braggnn_conv braggnn_fc braggnn_nlb1x1 braggnn_nlb_core braggnn_inference braggnn_inference_opt braggnn_batch

.DEFAULT_GOAL := braggnn_inference

# compile the Verilated model in parallel
BUILD_ARGS ?= -j$(shell nproc)

SCALA_SRCS := $(shell find ../src -name '*.scala') ../build.sbt
GENCMD = (cd ../ ; sbt "runMain xccel.$(HWMODULENAME)")
