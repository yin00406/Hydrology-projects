# Input & Output
trend_path <- file.path("DATA", "trend_wqd.csv")
meta_path <- file.path("DATA", "meta_trend_wqd.csv")
out_dir <- "FIGURE"
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
trend <- read.csv(trend_path, check.names = FALSE, stringsAsFactors = FALSE)
meta <- read.csv(meta_path, check.names = FALSE, stringsAsFactors = FALSE)

meta_sub <- meta[, c("sample_id", "source")]
df <- merge(trend, meta_sub, by = "sample_id", all.x = TRUE, sort = FALSE)

df$sample_date <- as.Date(df$sample_date)

exclude_cols <- c("sample_id", "sample_date", "wqid")
analyte_cols <- setdiff(names(trend), exclude_cols)

source_levels <- c("lake", "groundwater", "streams")
source_colors <- c(lake = "#1f77b4", groundwater = "#2ca02c", streams = "#ff7f0e")

format_num <- function(x) {
  if (is.na(x)) return("NA")
  formatC(x, digits = 3, format = "g") # g: "general" format, i.e., scientific notation
}

for (analyte in analyte_cols) { # loop through each analyte column
  y <- df[[analyte]]
  x <- df$sample_date
  src <- tolower(as.character(df$source))

  # Drop missing values
  valid <- !is.na(x) & !is.na(y)
  xv <- x[valid]
  yv <- y[valid]
  srcv <- src[valid]

  slope <- NA_real_
  pval <- NA_real_
  fit <- NULL

  if (length(yv) >= 3 && length(unique(xv)) >= 2) { # 3 points as threshold given it's more robust
    fit <- lm(yv ~ as.numeric(xv))
    coefs <- summary(fit)$coefficients
    # print(coefs)
    slope <- unname(coefs[2, 1])
    pval <- unname(coefs[2, 4])
  }

  title_txt <- paste0( # paste0: join strings with no separator
    analyte,
    " | slope=", format_num(slope),
    " | p-value=", format_num(pval)
  )

  out_file <- file.path(out_dir, paste0(analyte, ".png"))
  png(filename = out_file, width = 1800, height = 1080, res = 180)
  par(
    mgp = c(2, 0.6, 0), # title / tick label / axis line spacing
    mar = c(7, 4.5, 3.5, 1.2), # plot margins
    font.lab = 2, # bold axis labels
    cex.axis = 1.4, # tick-label font size
    cex.lab = 1.6, # axis-title font size
    cex.main = 1.6 # main title font size
  )

  plot(
    xv, yv,
    type = "n",
    xlab = "sample_date",
    ylab = analyte,
    main = title_txt
  )

  for (s in source_levels) {
    idx <- srcv == s
    if (any(idx)) {
      points(xv[idx], yv[idx], col = source_colors[s], pch = 16)
    }
  }

  if (!is.null(fit)) {
    ord <- order(xv) # gets the index positions that would sort xv from smallest to largest.
    cf <- coef(fit)
    pred <- cf[1] + cf[2] * as.numeric(xv[ord])
    lines(xv[ord], pred, col = "black", lwd = 2)
  }

  legend_labels <- c(source_levels, "linear fit")
  legend_cols <- c(source_colors[source_levels], "black")
  legend_pch <- c(16, 16, 16, NA)
  legend_lty <- c(NA, NA, NA, 1)

  legend(
    "bottom",
    legend = legend_labels,
    col = legend_cols,
    pch = legend_pch,
    lty = legend_lty,
    cex = 1.4, # legend font size
    pt.cex = 2,
    bty = "n",
    horiz = TRUE,
    inset = c(0, -0.30),
    xpd = NA
  )

  dev.off()
}

cat("Saved", length(analyte_cols), "figures to", out_dir)
