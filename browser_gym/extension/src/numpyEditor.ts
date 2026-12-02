import {
  insertCompletionText, pickedCompletion,
  type Completion, type CompletionContext, type CompletionResult
} from '@codemirror/autocomplete';
import { syntaxTree } from '@codemirror/language';
import { RangeSetBuilder, type EditorState } from '@codemirror/state';
import { Decoration, ViewPlugin, type DecorationSet, type EditorView, type ViewUpdate } from '@codemirror/view';
import type { SyntaxNode } from '@lezer/common';
import '../style/numpyEditor.css';

type Entry = [name: string, detail: string, info: string, type?: 'namespace' | 'constant' | 'class'];

// Common call forms used at the dojo. The running kernel supplements this list
// with the rest of its installed API and names from the learner's notebook.
const api: Record<string, Entry[]> = {
  '': [
    ['abs', '(x)', 'Take the absolute value element by element.'],
    ['add', '(x1, x2)', 'Add two arrays using broadcasting. Its at method accumulates repeated indices.'],
    ['all', '(a, axis=None)', 'Test whether every element along an axis is true.'],
    ['allclose', '(a, b, rtol=1e-5, atol=1e-8)', 'Test whether all corresponding values agree within the tolerances.'],
    ['amax', '(a, axis=None)', 'Return the maximum along an axis.'],
    ['any', '(a, axis=None)', 'Test whether any element along an axis is true.'],
    ['arange', '([start,] stop[, step], dtype=None)', 'Generate evenly spaced values below stop. With one argument, start at zero.'],
    ['argmax', '(a, axis=None)', 'Return the index of the first maximum along an axis.'],
    ['argmin', '(a, axis=None)', 'Return the index of the first minimum along an axis.'],
    ['argsort', '(a, axis=-1, kind=None)', 'Return the indices that would sort an array along an axis.'],
    ['array', '(object, dtype=None)', 'Build an array from a sequence or another array.'],
    ['asarray', '(a, dtype=None)', 'Interpret the input as an array, sharing storage when possible.'],
    ['bincount', '(x, weights=None, minlength=0)', 'Accumulate counts or weights by nonnegative integer index.'],
    ['bool_', 'dtype', 'Boolean scalar type used for masks.', 'class'],
    ['broadcast_to', '(array, shape)', 'Broadcast to a shape as a read-only view.'],
    ['clip', '(a, a_min, a_max)', 'Clamp values to lower and upper bounds.'],
    ['concatenate', '(arrays, axis=0)', 'Join arrays along an existing axis.'],
    ['cos', '(x)', 'Compute the cosine of angles in radians.'],
    ['count_nonzero', '(a, axis=None)', 'Count nonzero elements along the selected axes.'],
    ['cumsum', '(a, axis=None)', 'Return cumulative sums along an axis.'],
    ['diag', '(v, k=0)', 'Extract a diagonal from a matrix or construct one from a vector.'],
    ['diff', '(a, n=1, axis=-1)', 'Compute consecutive differences along an axis.'],
    ['dot', '(a, b)', 'Compute a dot product, or a sum product over the last and second-to-last axes.'],
    ['dtype', '(dtype)', 'Describe the element type of an array.', 'class'],
    ['einsum', '(subscripts, *operands)', 'Contract labeled tensor axes using Einstein summation.'],
    ['empty', '(shape, dtype=float)', 'Allocate an array without initializing its numeric values.'],
    ['exp', '(x)', 'Exponentiate each element. Shift logits before exponentiating to avoid overflow.'],
    ['expand_dims', '(a, axis)', 'Insert a length-one axis.'],
    ['eye', '(N, M=None, k=0)', 'Create a matrix with ones on the chosen diagonal.'],
    ['fft', 'module', 'Discrete Fourier transforms and frequency grids.', 'namespace'],
    ['finfo', '(dtype)', 'Look up precision limits for a floating-point type.', 'class'],
    ['flatnonzero', '(a)', 'Return the indices of nonzero elements in the flattened array.'],
    ['float32', 'dtype', 'Single-precision floating-point scalar type.', 'class'],
    ['float64', 'dtype', 'Double-precision floating-point scalar type.', 'class'],
    ['floor', '(x)', 'Round each element down toward negative infinity.'],
    ['full', '(shape, fill_value, dtype=None)', 'Create an array filled with a specified value.'],
    ['inf', 'constant', 'Positive floating-point infinity.', 'constant'],
    ['int32', 'dtype', 'Signed 32-bit integer scalar type.', 'class'],
    ['int64', 'dtype', 'Signed 64-bit integer scalar type.', 'class'],
    ['isclose', '(a, b, rtol=1e-5, atol=1e-8)', 'Compare values elementwise with relative and absolute tolerances.'],
    ['isfinite', '(x)', 'Identify elements that are finite.'],
    ['isnan', '(x)', 'Identify elements that are NaN.'],
    ['issubdtype', '(arg1, arg2)', 'Test whether one dtype is below another in the NumPy type hierarchy.'],
    ['linalg', 'module', 'Matrix decompositions, norms, and linear systems.', 'namespace'],
    ['linspace', '(start, stop, num=50)', 'Return evenly spaced samples over an interval.'],
    ['log', '(x)', 'Compute the natural logarithm elementwise.'],
    ['log1p', '(x)', 'Compute log(1 + x) accurately for values close to zero.'],
    ['matmul', '(x1, x2)', 'Multiply matrices with broadcasting over leading axes.'],
    ['max', '(a, axis=None, out=None, keepdims=False)', 'Reduce to the maximum, optionally retaining size-one axes.'],
    ['maximum', '(x1, x2)', 'Choose the larger value at each broadcast position.'],
    ['mean', '(a, axis=None, dtype=None, out=None, keepdims=False)', 'Compute the arithmetic mean over selected axes.'],
    ['min', '(a, axis=None, out=None, keepdims=False)', 'Reduce to the minimum over selected axes.'],
    ['minimum', '(x1, x2)', 'Choose the smaller value at each broadcast position.'],
    ['multiply', '(x1, x2)', 'Multiply values elementwise with broadcasting.'],
    ['nan', 'constant', 'Floating-point value representing a missing or undefined result.', 'constant'],
    ['ndarray', 'array type', 'NumPy’s multidimensional, homogeneous array type.', 'class'],
    ['newaxis', 'constant', 'Insert a length-one dimension when indexing an array.', 'constant'],
    ['nonzero', '(a)', 'Return one index array per dimension for the nonzero elements.'],
    ['ones', '(shape, dtype=None)', 'Create an array filled with ones.'],
    ['ones_like', '(a, dtype=None)', 'Create ones matching the input shape and, by default, its dtype.'],
    ['pad', '(array, pad_width, mode="constant")', 'Add padding along each axis.'],
    ['percentile', '(a, q, axis=None)', 'Compute percentiles over the selected axes.'],
    ['pi', 'constant', 'The circle constant π.', 'constant'],
    ['prod', '(a, axis=None)', 'Compute the product over selected axes.'],
    ['random', 'module', 'Random sampling, generators, and distributions.', 'namespace'],
    ['ravel', '(a, order="C")', 'Return a contiguous, flattened array.'],
    ['repeat', '(a, repeats, axis=None)', 'Repeat elements along an axis.'],
    ['reshape', '(a, shape, order="C")', 'Give the same data a new shape, copying only when needed.'],
    ['searchsorted', '(a, v, side="left")', 'Find insertion indices in a sorted one-dimensional array.'],
    ['sin', '(x)', 'Compute the sine of angles in radians.'],
    ['sort', '(a, axis=-1)', 'Return a sorted copy along an axis.'],
    ['split', '(ary, indices_or_sections, axis=0)', 'Split an array into smaller arrays along an axis.'],
    ['sqrt', '(x)', 'Compute the elementwise square root.'],
    ['square', '(x)', 'Square each element.'],
    ['squeeze', '(a, axis=None)', 'Remove size-one dimensions.'],
    ['stack', '(arrays, axis=0)', 'Join arrays along a new axis.'],
    ['std', '(a, axis=None, dtype=None, out=None, ddof=0)', 'Compute the standard deviation along selected axes.'],
    ['sum', '(a, axis=None, dtype=None, out=None, keepdims=False)', 'Sum elements, retaining reduced axes when requested.'],
    ['swapaxes', '(a, axis1, axis2)', 'Exchange two array axes.'],
    ['take_along_axis', '(arr, indices, axis)', 'Gather values using indices along the specified axis.'],
    ['tanh', '(x)', 'Compute the elementwise hyperbolic tangent.'],
    ['transpose', '(a, axes=None)', 'Permute the axes, reversing their order by default.'],
    ['tril', '(m, k=0)', 'Zero the part of a matrix above the selected diagonal.'],
    ['unique', '(ar, return_index=False, return_inverse=False, return_counts=False, axis=None)', 'Find unique elements, optionally returning group labels and counts.'],
    ['where', '(condition, x, y)', 'Select between x and y at each broadcast position.'],
    ['zeros', '(shape, dtype=float)', 'Create an array filled with zeros.'],
    ['zeros_like', '(a, dtype=None)', 'Create zeros matching the input shape and, by default, its dtype.']
  ],
  linalg: [
    ['cholesky', '(a)', 'Factor a positive-definite Hermitian matrix.'],
    ['det', '(a)', 'Compute a matrix determinant.'],
    ['eig', '(a)', 'Return eigenvalues and right eigenvectors of a square matrix.'],
    ['eigh', '(a)', 'Return eigenvalues and eigenvectors of a Hermitian or real symmetric matrix.'],
    ['inv', '(a)', 'Compute the inverse of a square matrix.'],
    ['lstsq', '(a, b, rcond=None)', 'Solve a linear least-squares problem.'],
    ['norm', '(x, ord=None, axis=None, keepdims=False)', 'Compute vector or matrix norms along the chosen axes.'],
    ['pinv', '(a)', 'Compute a Moore–Penrose pseudoinverse.'],
    ['qr', '(a, mode="reduced")', 'Factor a matrix into orthogonal and upper-triangular factors.'],
    ['solve', '(a, b)', 'Solve a full-rank square linear system.'],
    ['svd', '(a, full_matrices=True, compute_uv=True, hermitian=False)', 'Factor a matrix into singular vectors and singular values.']
  ],
  random: [
    ['default_rng', '(seed=None)', 'Construct a Generator. Pass a fixed seed for a reproducible practice run.'],
    ['Generator', '(bit_generator)', 'Generator type for methods such as normal, choice, and integers.', 'class'],
    ['choice', '(a, size=None, replace=True, p=None)', 'Sample from a one-dimensional population.'],
    ['normal', '(loc=0, scale=1, size=None)', 'Draw samples from a normal distribution.'],
    ['uniform', '(low=0, high=1, size=None)', 'Draw samples uniformly over an interval.']
  ],
  fft: [
    ['fft', '(a, n=None, axis=-1)', 'Compute the one-dimensional discrete Fourier transform.'],
    ['fftfreq', '(n, d=1)', 'Return the sample frequencies of the discrete Fourier transform.'],
    ['ifft', '(a, n=None, axis=-1)', 'Compute the inverse discrete Fourier transform.'],
    ['rfft', '(a, n=None, axis=-1)', 'Compute the nonredundant Fourier terms of real input.']
  ],
  add: [['at', '(a, indices, b)', 'Accumulate into a in place. Repeated indices contribute repeatedly.']],
  maximum: [['at', '(a, indices, b)', 'Update indexed elements of a in place with their maxima.']],
  multiply: [['at', '(a, indices, b)', 'Multiply into indexed elements of a in place, including repeats.']]
};

function insertMember(view: EditorView, completion: Completion, from: number, to: number) {
  // Completing in the middle of an existing member replaces its suffix too.
  const member = syntaxTree(view.state).resolveInner(to, 1);
  const end = member.name === 'PropertyName' && member.from <= from ? member.to : to;
  view.dispatch({
    ...insertCompletionText(view.state, completion.label, from, end),
    annotations: pickedCompletion.of(completion)
  });
}

const catalog = new Map(Object.entries(api).map(([path, entries]) =>
  [path, entries.map(([label, detail, info, type]) => ({ label, detail, info, type: type ?? ('function' as const), apply: insertMember }))]
));

/** Follow only a dotted path rooted at a Python identifier, never a suffix of obj.np or a call. */
function namespaceOf(state: EditorState, object: SyntaxNode | null): string | null {
  const parts: string[] = [];
  while (object?.name === 'MemberExpression') {
    const property = object.getChild('PropertyName');
    if (!property) return null;
    parts.unshift(state.sliceDoc(property.from, property.to));
    object = object.firstChild;
  }
  if (object?.name !== 'VariableName' || !/^(np|numpy)$/.test(state.sliceDoc(object.from, object.to))) return null;
  return parts.join('.');
}

export function pythonCodeAt(state: EditorState, pos: number): boolean {
  for (let node: SyntaxNode | null = syntaxTree(state).resolveInner(pos, -1); node; node = node.parent) {
    // Expressions interpolated into an f-string are Python code again.
    if (node.name === 'FormatReplacement') return true;
    if (['Comment', 'String', 'FormatString', 'FormatSpec'].includes(node.name)) return false;
  }
  return true;
}

export function numpyCompletions(context: CompletionContext): CompletionResult | null {
  const node = syntaxTree(context.state).resolveInner(context.pos, -1);
  if ((node.name !== 'PropertyName' && node.name !== '.') || node.parent?.name !== 'MemberExpression') return null;
  const path = namespaceOf(context.state, node.parent.firstChild);
  const options = path === null ? undefined : catalog.get(path);
  if (!options || !pythonCodeAt(context.state, context.pos)) return null;
  return { from: node.name === '.' ? context.pos : node.from, options, validFor: /^\w*$/ };
}

const marks = {
  namespace: Decoration.mark({ class: 'dojo-numpy-namespace' }),
  function: Decoration.mark({ class: 'dojo-numpy-function' }),
  class: Decoration.mark({ class: 'dojo-numpy-type' }),
  constant: Decoration.mark({ class: 'dojo-numpy-constant' })
};

function numpyMarks(view: EditorView): DecorationSet {
  const builder = new RangeSetBuilder<Decoration>();
  const tree = syntaxTree(view.state);
  for (const { from, to } of view.visibleRanges) {
    tree.iterate({ from, to, enter(ref) {
      if (ref.name !== 'VariableName' && ref.name !== 'PropertyName') return;
      const node = ref.node;
      const label = view.state.sliceDoc(node.from, node.to);
      if (node.name === 'VariableName') {
        if ((label === 'np' || label === 'numpy') &&
            (node.parent?.name === 'MemberExpression' || node.parent?.name === 'ImportStatement')) {
          builder.add(node.from, node.to, marks.namespace);
        }
        return;
      }
      if (node.parent?.name !== 'MemberExpression') return;
      const path = namespaceOf(view.state, node.parent.firstChild);
      const option = path === null ? undefined : catalog.get(path)?.find(item => item.label === label);
      if (option) builder.add(node.from, node.to, marks[option.type]);
    } });
  }
  return builder.finish();
}

export const numpyHighlighting = ViewPlugin.fromClass(class {
  decorations: DecorationSet;
  constructor(view: EditorView) { this.decorations = numpyMarks(view); }
  update(update: ViewUpdate) {
    if (update.docChanged || update.viewportChanged || syntaxTree(update.startState) !== syntaxTree(update.state)) {
      this.decorations = numpyMarks(update.view);
    }
  }
}, { decorations: plugin => plugin.decorations });
