#!/usr/bin/env Rscript
## Forward PBK with rPBK (Qonfluens/rPBK): hair concentration at t_end for
## each individual, from its own rates and its piecewise-constant intake.
##
## Usage: Rscript R/pbk_rpbk.R <in_dir> <out_csv>
##   <in_dir>/rates.csv    id, ka, ke, khair, kdil         (1/h)
##   <in_dir>/profiles.csv id, time, value                 (h, intake into the gut)
##   <in_dir>/t_end.txt    one number (h)
## Output: id, hair (same units as the Python fallback, before conc_scale).
##
## Model (same as impregnation/pbk.py): compartments gut, central, hair;
## E[i, j] = rate j -> i; intake enters the gut (exposurePBK(compartment = "gut")).
suppressPackageStartupMessages(library(rPBK))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) stop("usage: Rscript pbk_rpbk.R <in_dir> <out_csv>")
in_dir <- args[1]; out_csv <- args[2]

rates <- read.csv(file.path(in_dir, "rates.csv"))
prof <- read.csv(file.path(in_dir, "profiles.csv"))
t_end <- as.numeric(readLines(file.path(in_dir, "t_end.txt")))
cc <- c("gut", "central", "hair")

hair <- vapply(seq_len(nrow(rates)), function(i) {
  r <- rates[i, ]
  E <- matrix(0, 3, 3, dimnames = list(cc, cc))
  E["gut", "gut"] <- -r$ka
  E["central", "gut"] <- r$ka
  E["central", "central"] <- -(r$ke + r$khair)
  E["hair", "central"] <- r$khair
  E["hair", "hair"] <- -r$kdil
  p <- prof[prof$id == r$id, ]
  expo <- exposurePBK(time = p$time, value = p$value, compartment = "gut")
  resp <- responsePBK(list(E = E, col_compartment = cc), expo,
                      time = t_end, compartment = "hair", n_draws = 1)
  as.numeric(resp$C[1, 1])
}, numeric(1))

write.csv(data.frame(id = rates$id, hair = hair), out_csv, row.names = FALSE)
cat("rPBK", as.character(packageVersion("rPBK")), ":", nrow(rates), "individuals ->", out_csv, "\n")
