#!/usr/bin/env Rscript
## Export real landscape layers (spacemodR / terra) to the prototype format.
##
## One folder per spatial block, read by impregnation/landscape.py
## (load_external_block) and used with:  python3 generate.py --external-blocks DIR1 DIR2 ...
##   meta.json            nrow, ncol, cell_m, crs, xmin, ymax, layers, info
##   <layer>.f32          raw float32, little-endian, row-major, north up
## Layers: landclass (0 crop, 1 grassland, 2 wood), crop (crop index 0..G-1 in
## the order of config "crops", -1 otherwise), organic (0/1), hedge (0/1),
## road (0/1); optional hs (habitat suitability 0..1) and resistance (>= 1).
## The cell size must be an integer multiple of the config's cell_m (1 m): coarser cells
## (e.g. 4 or 5 m) are repeated to 1 m when the prototype loads the block. Optional
## layer hedge_axis (centre lines) gives exact hedge lengths.
##
## Usage:
##   Rscript R/export_spacemodR_layers.R --demo data/external_demo
##     builds a small block from sf features with spacemodR::habitat() and
##     habitat_raster() (HS = feature weights), as a worked example.
##   In your own script: source("R/export_spacemodR_layers.R"); export_block(r, dir)
##     with `r` a terra SpatRaster whose layer names are the ones above
##     (e.g. built from get_ocsge() + RPG + BD TOPO haies/routes).

suppressPackageStartupMessages({ library(terra) })

export_block <- function(r, out_dir, info = list()) {
  need <- c("landclass", "crop", "organic", "hedge", "road")
  miss <- setdiff(need, names(r))
  if (length(miss)) stop("missing layers: ", paste(miss, collapse = ", "))
  if (abs(res(r)[1] - res(r)[2]) > 1e-9) stop("cells must be square")
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  keep <- intersect(c(need, "hs", "resistance", "hedge_axis"), names(r))
  files <- character(0)
  for (ly in keep) {
    m <- as.matrix(r[[ly]], wide = TRUE)            # row 1 = north
    m[is.na(m)] <- if (ly == "crop") -1 else 0
    con <- file(file.path(out_dir, paste0(ly, ".f32")), "wb")
    writeBin(as.numeric(t(m)), con, size = 4, endian = "little")   # row-major
    close(con)
    files[ly] <- paste0(ly, ".f32")
  }
  q <- function(x) paste0('"', x, '"')
  kv <- function(l) paste(sprintf('%s: %s', q(names(l)),
                                  vapply(l, function(v) if (is.character(v)) q(v) else format(v), "")),
                          collapse = ", ")
  e <- ext(r)
  json <- sprintf(paste0('{"nrow": %d, "ncol": %d, "cell_m": %s, "crs": %s, ',
                         '"xmin": %s, "ymax": %s, "layers": {%s}, "info": {%s}}'),
                  nrow(r), ncol(r), format(res(r)[1]), q(gsub('"', "'", crs(r, describe = TRUE)$code %||% "")),
                  format(e[1], digits = 12), format(e[4], digits = 12),
                  kv(as.list(files)), kv(info))
  writeLines(json, file.path(out_dir, "meta.json"))
  invisible(out_dir)
}

`%||%` <- function(a, b) if (is.null(a) || length(a) == 0 || is.na(a)) b else a

demo_block <- function(out_dir, cell = 4, n = 512) {
  suppressPackageStartupMessages({ library(sf); library(spacemodR) })
  ext_m <- cell * n
  ground <- rast(nrows = n, ncols = n, xmin = 0, xmax = ext_m, ymin = 0, ymax = ext_m,
                 crs = "EPSG:2154")
  sq <- function(x0, y0, x1, y1) st_polygon(list(rbind(c(x0, y0), c(x1, y0), c(x1, y1), c(x0, y1), c(x0, y0))))
  half <- ext_m / 2
  fields <- st_sfc(sq(0, 0, half, half), sq(half, 0, ext_m, half),
                   sq(0, half, half, ext_m), sq(half, half, ext_m, ext_m), crs = 2154)
  hedges <- st_sfc(st_linestring(rbind(c(half, 0), c(half, ext_m))),
                   st_linestring(rbind(c(0, half), c(ext_m, half))), crs = 2154)
  road <- st_sfc(st_linestring(rbind(c(0, 0.2 * ext_m), c(ext_m, 0.3 * ext_m))), crs = 2154)
  # habitat suitability with spacemodR: weights per feature, hedges on top
  hab <- habitat(st_sf(geometry = c(fields, hedges, road)),
                 habitat = TRUE,
                 weight = c(0.30, 0.30, 0.55, 0.90, 0.95, 0.95, 0.05),
                 priority = c(1, 1, 1, 1, 2, 2, 3))
  hs <- habitat_raster(ground, hab)
  hs <- ifel(is.na(hs), 0, hs)
  landclass <- rasterize(vect(st_sf(v = c(0, 0, 1, 2), geometry = fields)), ground, field = "v")
  crop <- rasterize(vect(st_sf(v = c(0, 1, -1, -1), geometry = fields)), ground, field = "v")
  organic <- rasterize(vect(st_sf(v = c(0, 1, 0, 0), geometry = fields)), ground, field = "v")
  hedge <- rasterize(vect(st_sf(geometry = hedges)), ground, background = 0)
  rd <- rasterize(vect(st_sf(geometry = road)), ground, background = 0, touches = TRUE)
  r <- c(landclass, crop, organic, hedge, rd, hs)
  names(r) <- c("landclass", "crop", "organic", "hedge", "road", "hs")
  export_block(r, out_dir, info = list(source = "spacemodR demo",
                                       spacemodR = as.character(packageVersion("spacemodR"))))
  cat("demo block written to", out_dir, "\n")
}

if (sys.nframe() == 0) {
  a <- commandArgs(trailingOnly = TRUE)
  if (length(a) == 2 && a[1] == "--demo") demo_block(a[2]) else
    cat("usage: Rscript R/export_spacemodR_layers.R --demo <out_dir>\n",
        "   or: source() it and call export_block(spatraster, out_dir)\n")
}
