package io.github.pfeiferb72.puzzle;

import android.content.ActivityNotFoundException;
import android.graphics.Bitmap;
import android.graphics.Matrix;
import android.net.Uri;
import android.os.Bundle;
import android.view.Menu;
import android.view.MenuItem;
import android.view.View;
import android.widget.Button;
import android.widget.EditText;
import android.widget.ImageView;
import android.widget.TextView;

import androidx.activity.EdgeToEdge;
import androidx.activity.OnBackPressedCallback;
import androidx.activity.result.ActivityResultLauncher;
import androidx.activity.result.PickVisualMediaRequest;
import androidx.activity.result.contract.ActivityResultContracts;
import androidx.annotation.Nullable;
import androidx.annotation.StringRes;
import androidx.appcompat.app.AlertDialog;
import androidx.appcompat.app.AppCompatActivity;
import androidx.lifecycle.ViewModelProvider;

import com.google.android.material.appbar.MaterialToolbar;
import com.google.android.material.button.MaterialButtonToggleGroup;
import com.google.android.material.dialog.MaterialAlertDialogBuilder;
import com.google.android.material.snackbar.Snackbar;

import io.github.pfeiferb72.puzzle.engine.Match;
import io.github.pfeiferb72.puzzle.engine.PieceShape;

import java.io.File;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/** Zeigt das Puzzle, nimmt Fotos entgegen und markiert den gefundenen Platz. */
public final class MainActivity extends AppCompatActivity {

    private static final String BOX = "karton";
    private static final String PIECE = "teil";
    private static final String PROGRESS = "stand";
    /** Ein Foto vom Karton hat fast immer Rand, ein Bild aus dem Netz nicht. */
    private static final float CAMERA_INSET = 0.1f;

    private static final int[] SUGGESTION_BUTTONS = {R.id.suggestion_1, R.id.suggestion_2,
            R.id.suggestion_3};

    private PuzzleModel model;
    private PuzzleModel.State state = new PuzzleModel.State();
    private List<PuzzleModel.Suggestion> shown = Collections.emptyList();

    private View welcome;
    private View content;
    private View busyBar;
    private View result;
    private TextView hint;
    private TextView certainty;
    private TextView turn;
    private TextView position;
    private ImageView pieceImage;
    private MaterialButtonToggleGroup suggestions;
    private MaterialButtonToggleGroup viewSwitch;
    private PuzzleView puzzle;
    private Button takePiece;
    private Button takeProgress;
    private Menu menu;

    private ActivityResultLauncher<CropActivity.Request> crop;
    private ActivityResultLauncher<CropActivity.Request> cropPiece;
    private ActivityResultLauncher<Uri> cameraBox;
    private ActivityResultLauncher<Uri> cameraPiece;
    private ActivityResultLauncher<Uri> cameraProgress;
    private ActivityResultLauncher<PickVisualMediaRequest> galleryBox;
    private ActivityResultLauncher<PickVisualMediaRequest> galleryPiece;
    private ActivityResultLauncher<PickVisualMediaRequest> galleryProgress;

    @Override
    protected void onCreate(@Nullable Bundle saved) {
        EdgeToEdge.enable(this);
        super.onCreate(saved);
        setContentView(R.layout.activity_main);
        Insets.apply(findViewById(R.id.root));
        registerLaunchers();
        bindViews();
        model = new ViewModelProvider(this).get(PuzzleModel.class);
        model.state().observe(this, this::render);
        model.messages().observe(this, this::showMessage);
        getOnBackPressedDispatcher().addCallback(this, backToResult);
    }

    /** Zurück aus der Auswahl führt zum letzten Ergebnis. */
    private final OnBackPressedCallback backToResult = new OnBackPressedCallback(false) {
        @Override
        public void handleOnBackPressed() {
            model.setChoosing(false);
        }
    };

    private void registerLaunchers() {
        crop = registerForActivityResult(new CropActivity.Contract(), saved -> {
            if (saved) {
                lastPiece = null;
                model.showProgress = false;
                model.reload();
            }
        });
        cropPiece = registerForActivityResult(new CropActivity.Contract(), saved -> {
            if (saved) {
                model.findPiece(Uri.fromFile(CropActivity.croppedPiece(this)));
            }
        });
        cameraBox = camera(() -> crop.launch(
                new CropActivity.Request(photoUri(BOX), false, CAMERA_INSET)));
        cameraPiece = camera(() -> model.findPiece(photoUri(PIECE)));
        cameraProgress = camera(() -> model.setProgress(photoUri(PROGRESS)));
        galleryBox = registerForActivityResult(new ActivityResultContracts.PickVisualMedia(),
                uri -> {
                    if (uri != null) {
                        crop.launch(new CropActivity.Request(uri, false, 0));
                    }
                });
        galleryPiece = registerForActivityResult(new ActivityResultContracts.PickVisualMedia(),
                uri -> {
                    if (uri != null) {
                        lastPiece = uri;
                        model.findPiece(uri);
                    }
                });
        galleryProgress = registerForActivityResult(new ActivityResultContracts.PickVisualMedia(),
                uri -> {
                    if (uri != null) {
                        model.setProgress(uri);
                    }
                });
    }

    /** Zuletzt gewähltes Teilebild aus der Galerie; {@code null} = das Kamerafoto. */
    @Nullable
    private Uri lastPiece;

    private ActivityResultLauncher<Uri> camera(Runnable onSuccess) {
        return registerForActivityResult(new ActivityResultContracts.TakePicture(), taken -> {
            if (taken) {
                onSuccess.run();
            }
        });
    }

    private void bindViews() {
        welcome = findViewById(R.id.welcome);
        content = findViewById(R.id.content);
        busyBar = findViewById(R.id.busy_bar);
        result = findViewById(R.id.result);
        hint = findViewById(R.id.hint);
        certainty = findViewById(R.id.certainty);
        turn = findViewById(R.id.turn);
        position = findViewById(R.id.position);
        pieceImage = findViewById(R.id.piece_image);
        suggestions = findViewById(R.id.suggestions);
        viewSwitch = findViewById(R.id.view_switch);
        puzzle = findViewById(R.id.puzzle);
        takePiece = findViewById(R.id.take_piece);
        takeProgress = findViewById(R.id.take_progress);

        MaterialToolbar toolbar = findViewById(R.id.toolbar);
        toolbar.inflateMenu(R.menu.main);
        menu = toolbar.getMenu();
        toolbar.setOnMenuItemClickListener(this::onMenu);

        findViewById(R.id.welcome_gallery).setOnClickListener(v -> pick(galleryBox));
        findViewById(R.id.welcome_camera).setOnClickListener(v -> takePhoto(cameraBox, BOX));
        takePiece.setOnClickListener(v -> {
            lastPiece = null;
            takePhoto(cameraPiece, PIECE);
        });
        takeProgress.setOnClickListener(v -> {
            if (leftButton() == R.string.choose_other) {
                model.setChoosing(true);
            } else if (leftButton() == R.string.back) {
                model.setChoosing(false);
            } else {
                takePhoto(cameraProgress, PROGRESS);
            }
        });
        puzzle.setOnPick((x, y) -> {
            if (state.choosing && state.busy == 0) {
                model.choosePiece(x, y);
            }
        });
        suggestions.addOnButtonCheckedListener((group, id, checked) -> {
            for (int i = 0; checked && i < SUGGESTION_BUTTONS.length; i++) {
                if (SUGGESTION_BUTTONS[i] == id) {
                    select(i);
                }
            }
        });
        viewSwitch.addOnButtonCheckedListener((group, id, checked) -> {
            if (checked && model.showProgress != (id == R.id.show_progress)) {
                model.showProgress = id == R.id.show_progress;
                renderPicture();
                puzzle.post(puzzle::focusSelected);
            }
        });
    }

    private boolean onMenu(MenuItem item) {
        int id = item.getItemId();
        if (id == R.id.menu_piece_gallery) {
            pick(galleryPiece);
        } else if (id == R.id.menu_piece_crop) {
            cropPiece();
        } else if (id == R.id.menu_piece_choose) {
            model.setChoosing(true);
        } else if (id == R.id.menu_progress_camera) {
            takePhoto(cameraProgress, PROGRESS);
        } else if (id == R.id.menu_progress_gallery) {
            pick(galleryProgress);
        } else if (id == R.id.menu_progress_remove) {
            model.removeProgress();
        } else if (id == R.id.menu_count) {
            askCount();
        } else if (id == R.id.menu_new_gallery) {
            pick(galleryBox);
        } else if (id == R.id.menu_new_camera) {
            takePhoto(cameraBox, BOX);
        } else {
            return false;
        }
        return true;
    }

    private Uri photoUri(String name) {
        return ImageFiles.shareable(this, ImageFiles.cameraFile(this, name));
    }

    private void takePhoto(ActivityResultLauncher<Uri> camera, String name) {
        try {
            camera.launch(photoUri(name));
        } catch (ActivityNotFoundException e) {
            show(R.string.error_no_camera);
        }
    }

    private void pick(ActivityResultLauncher<PickVisualMediaRequest> gallery) {
        gallery.launch(new PickVisualMediaRequest.Builder()
                .setMediaType(ActivityResultContracts.PickVisualMedia.ImageOnly.INSTANCE)
                .build());
    }

    private void cropPiece() {
        Uri uri = lastPiece;
        if (uri == null) {
            File photo = ImageFiles.cameraFile(this, PIECE);
            if (!photo.isFile()) {
                show(R.string.hint_start);
                return;
            }
            uri = photoUri(PIECE);
        }
        cropPiece.launch(new CropActivity.Request(uri, true, 0.2f));
    }

    private void askCount() {
        View view = getLayoutInflater().inflate(R.layout.dialog_count, null);
        EditText input = view.findViewById(R.id.count);
        com.google.android.material.textfield.TextInputLayout layout =
                view.findViewById(R.id.count_layout);
        input.setText(String.valueOf(new PuzzleStore(this).pieces()));
        AlertDialog dialog = new MaterialAlertDialogBuilder(this)
                .setTitle(R.string.menu_count)
                .setView(view)
                .setNegativeButton(R.string.cancel, null)
                .setPositiveButton(R.string.save, null)
                .create();
        dialog.setOnShowListener(d -> dialog.getButton(AlertDialog.BUTTON_POSITIVE)
                .setOnClickListener(v -> {
                    int pieces = PuzzleStore.parsePieces(input.getText());
                    if (pieces == 0) {
                        layout.setError(getString(R.string.crop_count_error,
                                PuzzleStore.MIN_PIECES, PuzzleStore.MAX_PIECES));
                    } else {
                        dialog.dismiss();
                        model.setPieces(pieces);
                    }
                }));
        dialog.show();
    }

    private void render(PuzzleModel.State next) {
        boolean chose = state.choosing;
        state = next;
        boolean hasPuzzle = next.picture != null;
        boolean busy = next.busy != 0;
        welcome.setVisibility(next.loaded && !hasPuzzle ? View.VISIBLE : View.GONE);
        content.setVisibility(hasPuzzle ? View.VISIBLE : View.GONE);
        menu.setGroupVisible(R.id.group_puzzle, hasPuzzle);
        menu.setGroupEnabled(R.id.group_puzzle, !busy);
        menu.findItem(R.id.menu_progress_remove)
                .setVisible(hasPuzzle && next.progressPhoto != null);
        busyBar.setVisibility(busy ? View.VISIBLE : View.INVISIBLE);
        takePiece.setEnabled(!busy);
        takeProgress.setEnabled(!busy);
        takeProgress.setText(leftButton());
        menu.findItem(R.id.menu_piece_choose)
                .setVisible(hasPuzzle && next.piecesPhoto != null && !next.choosing);
        backToResult.setEnabled(next.choosing && !next.suggestions.isEmpty());

        // Nach dem Drehen des Handys kommt derselbe Stand erneut; dann gilt die alte Auswahl.
        if (next.suggestions != model.seen) {
            model.seen = next.suggestions;
            model.selected = 0;
            if (!next.suggestions.isEmpty()) {
                model.showProgress = next.progressPhoto != null;
            }
        }
        if (next.progressPhoto == null) {
            model.showProgress = false;
        }
        boolean fresh = next.suggestions != shown;
        if (fresh) {
            shown = next.suggestions;
            showSuggestionButtons();
        }
        viewSwitch.setVisibility(next.progressPhoto == null || next.choosing ? View.GONE
                : View.VISIBLE);
        viewSwitch.check(model.showProgress ? R.id.show_progress : R.id.show_picture);

        renderPicture();
        renderResult();
        if (next.choosing) {
            return;
        }
        if (fresh || chose) {
            if (shown.isEmpty()) {
                puzzle.showAll();
            } else {
                puzzle.post(puzzle::focusSelected);
            }
        }
    }

    /** Der linke Knopf bietet an, was gerade am ehesten als Nächstes kommt. */
    @StringRes
    private int leftButton() {
        if (state.choosing && !state.suggestions.isEmpty()) {
            return R.string.back;
        }
        if (!state.choosing && state.choices.size() > 1) {
            return R.string.choose_other;
        }
        return state.progressPhoto == null ? R.string.photograph_progress
                : R.string.update_progress;
    }

    private void renderPicture() {
        puzzle.setContentDescription(getString(state.choosing ? R.string.pieces_image
                : R.string.puzzle_image));
        if (state.choosing) {
            puzzle.setPicture(state.piecesPhoto);
            puzzle.setChoices(state.choices);
            return;
        }
        puzzle.setPicture(model.showProgress ? state.progressPhoto : state.picture);
        List<float[]> outlines = new ArrayList<>();
        for (PuzzleModel.Suggestion s : shown) {
            float[] outline = model.showProgress ? s.inProgress : s.inPicture;
            if (outline != null) {
                outlines.add(outline);
            }
        }
        puzzle.setMarkers(outlines, model.selected);
    }

    private void showSuggestionButtons() {
        suggestions.setVisibility(shown.size() > 1 ? View.VISIBLE : View.GONE);
        for (int i = 0; i < SUGGESTION_BUTTONS.length; i++) {
            findViewById(SUGGESTION_BUTTONS[i])
                    .setVisibility(i < shown.size() ? View.VISIBLE : View.GONE);
        }
        suggestions.check(SUGGESTION_BUTTONS[model.selected]);
    }

    private void select(int index) {
        if (index == model.selected || index >= shown.size()) {
            return;
        }
        model.selected = index;
        renderPicture();
        renderResult();
        puzzle.focusSelected();
    }

    private void renderResult() {
        boolean found = model.selected < shown.size() && !state.choosing;
        result.setVisibility(found ? View.VISIBLE : View.GONE);
        boolean unsure = found && shown.get(0).match.confidence < 0.45;
        if (state.busy != 0) {
            hint.setText(state.busy);
        } else if (state.choosing) {
            hint.setText(R.string.hint_choose);
        } else if (unsure) {
            hint.setText(R.string.low_certainty_tip);
        } else if (state.progressPhoto != null) {
            hint.setText(getString(R.string.hint_progress, state.filledPercent));
        } else {
            hint.setText(R.string.hint_start);
        }
        hint.setVisibility(found && !unsure && state.busy == 0 ? View.GONE : View.VISIBLE);
        if (!found) {
            return;
        }
        Match match = shown.get(model.selected).match;
        certainty.setText(certaintyText(match));
        turn.setText(turnText(match.rotation));
        String where = getString(R.string.position, match.row, state.rows, match.column,
                state.columns);
        if (state.kind == PieceShape.Kind.EDGE || state.kind == PieceShape.Kind.CORNER) {
            where = getString(R.string.kind_position, getString(
                    state.kind == PieceShape.Kind.EDGE ? R.string.kind_edge
                            : R.string.kind_corner), where);
        }
        if (match.fittingSides > 0) {
            where = getResources().getQuantityString(R.plurals.fits_neighbours,
                    match.fittingSides, where, match.fittingSides);
        }
        position.setText(where);
        pieceImage.setImageBitmap(turned(state.piece, (float) match.rotation));
    }

    @StringRes
    private int certaintyText(Match match) {
        if (model.selected > 0) {
            return R.string.certainty_other;
        }
        if (match.confidence >= 0.8) {
            return R.string.certainty_high;
        }
        return match.confidence >= 0.45 ? R.string.certainty_medium : R.string.certainty_low;
    }

    /** Ein Teil passt nur in vier Richtungen; gemessen an der Lage auf dem Foto. */
    private String turnText(double rotation) {
        int quarters = (int) Math.round(rotation / 90) % 4;
        switch (quarters) {
            case 1:
                return getString(R.string.turn_right);
            case 2:
                return getString(R.string.turn_half);
            case 3:
                return getString(R.string.turn_left);
            default:
                return getString(R.string.turn_none);
        }
    }

    private static Bitmap turned(Bitmap bitmap, float degrees) {
        Matrix matrix = new Matrix();
        matrix.setRotate(degrees);
        return Bitmap.createBitmap(bitmap, 0, 0, bitmap.getWidth(), bitmap.getHeight(), matrix,
                true);
    }

    private void showMessage(PuzzleModel.Message message) {
        if (message == null || !message.take()) {
            return;
        }
        Snackbar bar = Snackbar.make(content, message.text, 8000);
        bar.setTextMaxLines(5);
        bar.setAnchorView(takePiece);
        if (message.offerCrop) {
            bar.setAction(R.string.crop_piece_action, v -> cropPiece());
        }
        bar.show();
    }

    private void show(@StringRes int text) {
        Snackbar.make(findViewById(R.id.root), text, Snackbar.LENGTH_LONG).show();
    }
}
