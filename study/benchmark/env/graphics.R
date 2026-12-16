# Validate the R environment for Figs. S5, S7 and S9 without modifying it.
versions <- c(ggplot2="4.0.1", patchwork="1.3.2", scales="1.4.0", ragg="1.5.2",
              svglite="2.2.2", systemfonts="1.3.6", textshaping="1.1.0", gtable="0.3.6")
cat("Reference version R 4.5.2. Your version ", as.character(getRversion()), "\n", sep="")
actual <- vapply(names(versions), function(p) {
  if (requireNamespace(p, quietly=TRUE)) as.character(packageVersion(p)) else NA_character_
}, FUN.VALUE=character(1))
report <- data.frame(package=names(versions), reference=unname(versions),
                     installed=unname(actual), row.names=NULL)
print(report, row.names=FALSE)
if (anyNA(actual)) stop("One or more plotting packages are missing.")
if (!all(versions == actual)) warning("Package versions differ from the rendering environment.")
if (!capabilities("cairo")) stop("This build must support Cairo.")
if (!"Liberation Sans" %in% systemfonts::system_fonts()$family) stop("Install Liberation Sans.")

